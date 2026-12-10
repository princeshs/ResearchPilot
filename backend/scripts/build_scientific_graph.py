"""Build E5's Neo4j graph from corpus metadata and source-grounded scientific facts."""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.config import get_settings
from backend.app.evaluation.schemas import CorpusManifest
from backend.app.rag.arxiv_client import normalize_arxiv_id
from backend.app.rag.retrieval import HybridRetriever
from backend.app.rag.scientific_graph import ALIASES, EntityCanonicalizer, ScientificFact, ScientificFacts, ScientificGraph
from backend.app.schemas import DocumentChunk, PaperMetadata, S2PaperRecord

DATASETS = (
    "GLUE", "SuperGLUE", "SQuAD", "ImageNet", "CIFAR-10", "CIFAR-100", "COCO",
    "MNIST", "WMT 2014", "C4", "LibriSpeech", "LAION-5B", "LSUN",
)
METRICS = (
    "FID", "Fréchet Inception Distance", "BLEU", "ROUGE", "perplexity",
    "top-1 accuracy", "F1", "Inception Score", "bits per dimension",
)
MODELS = (
    "BERT", "T5", "GPT-3", "LLaMA", "RoBERTa", "ALBERT", "ELECTRA", "XLNet",
    "DDPM", "DDIM", "LDM", "latent diffusion models", "ControlNet", "DiT",
    "Transformer", "LoRA", "QLoRA", "Mistral 7B", "U-Net", "ResNet",
)


def extract_candidates(chunks: dict[str, DocumentChunk]) -> list[ScientificFact]:
    """Find conservative first-person claims naming a scientific entity."""
    rules = (
        ("Model", r"(?:propos\w*|introduc\w*|present\w*)", MODELS),
        ("Dataset", r"(?:evaluat\w*|benchmark\w*|compar\w*|test\w*)", DATASETS),
        ("Metric", r"(?:report\w*|measur\w*|obtain\w*|achiev\w*)", METRICS),
    )
    patterns = [
        (kind, re.compile(rf"\b(?:we|our)\b.{{0,120}}?\b{verb}\b.{{0,140}}?"
                          rf"(?<![\w-])({'|'.join(map(re.escape, names))})(?![\w-])", re.IGNORECASE))
        for kind, verb, names in rules
    ]
    facts = {}
    for chunk in sorted(chunks.values(), key=lambda value: (value.paper_id, value.chunk_index)):
        prose = " ".join(chunk.text.split())
        for sentence in re.split(r"(?<=[.!?])\s+", prose):
            for kind, pattern in patterns:
                match = pattern.search(sentence)
                if match:
                    name = match.group(1)
                    key = (chunk.paper_id, kind, name.casefold())
                    facts.setdefault(key, ScientificFact(
                        kind=kind, name=name, chunk_id=chunk.chunk_id, quote=match.group(),
                    ))
    return list(facts.values())


def cached_json(path: Path, table: str) -> list[str]:
    if not path.is_file():
        return []
    # Table names are selected within this script.
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        return [row[0] for row in db.execute(f"SELECT metadata_json FROM {table}")]


def paper_rows(manifest: CorpusManifest) -> list[dict]:
    settings = get_settings()
    arxiv = {
        meta.paper_id: meta
        for raw in cached_json(settings.cache_db_path, "arxiv_papers")
        if (meta := PaperMetadata.model_validate_json(raw))
    }
    s2_records = {
        normalize_arxiv_id(meta.arxiv_id): meta
        for raw in cached_json(settings.s2_cache_db_path, "s2_papers")
        if (meta := S2PaperRecord.model_validate_json(raw)).arxiv_id
    }
    s2_ids = {meta.s2_paper_id: paper_id for paper_id, meta in s2_records.items()}
    rows = []
    for item in manifest.papers:
        authors = arxiv[item.paper_id].authors if item.paper_id in arxiv else []
        meta = s2_records.get(item.paper_id)
        refs = set()
        if meta:
            authors = authors or meta.authors
            for ref in meta.references:
                target = normalize_arxiv_id(ref.arxiv_id) if ref.arxiv_id else s2_ids.get(ref.paper_id)
                if target and target != item.paper_id:
                    refs.add(target)
        rows.append(
            {"id": item.paper_id, "title": item.title, "url": item.arxiv_url,
             "authors": authors, "references": sorted(refs)}
        )
    return rows


def load_chunks(retriever: HybridRetriever, manifest: CorpusManifest) -> dict[str, DocumentChunk]:
    papers = {paper.paper_id for paper in manifest.papers}
    chunks = {}
    offset = None
    while True:
        points, offset = retriever.client.scroll(retriever.collection_name, limit=256, offset=offset)
        for point in points:
            chunk = DocumentChunk.model_validate(point.payload)
            if chunk.paper_id in papers:
                chunks[chunk.chunk_id] = chunk
        if offset is None:
            return chunks


def evidence_rows(facts: list[ScientificFact], chunks: dict[str, DocumentChunk],
                  canonicalizer: EntityCanonicalizer) -> list[dict]:
    rows = []
    for fact in sorted(facts, key=lambda fact: (fact.kind, fact.name.casefold(), fact.chunk_id)):
        chunk = chunks.get(fact.chunk_id)
        if chunk is None:
            raise ValueError(f"Unknown source chunk {fact.chunk_id}")
        quote = " ".join(fact.quote.split())
        if quote.casefold() not in " ".join(chunk.text.split()).casefold():
            raise ValueError(f"Quote for {fact.kind} {fact.name!r} is missing from {fact.chunk_id}")
        canonical, alias = canonicalizer.resolve(fact.kind, fact.name)
        aliases = sorted({alias, *(key for key, target in ALIASES.items() if target == canonical)})
        rows.append(
            {"kind": fact.kind, "entity_id": canonical, "aliases": aliases, "paper_id": chunk.paper_id,
             "chunk_id": chunk.chunk_id, "page": chunk.page_number, "quote": quote}
        )
    return rows


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=settings.eval_dir / "corpus_manifest.json")
    parser.add_argument("--facts", type=Path, help="Reviewed JSON with a facts list.")
    parser.add_argument("--extract-to", type=Path, help="Export lexical fact candidates and exit before writing to Neo4j.")
    parser.add_argument("--qdrant-path", type=Path, default=settings.qdrant_path)
    parser.add_argument("--collection", default=settings.qdrant_collection)
    args = parser.parse_args()
    if not args.extract_to and not args.facts:
        parser.error("Pass --extract-to for candidate generation or --facts to build the graph")
    if not args.extract_to and (not settings.neo4j_uri or not settings.neo4j_password):
        parser.error("Set NEO4J_URI and NEO4J_PASSWORD")
    manifest = CorpusManifest.model_validate_json(args.manifest.read_text())
    with HybridRetriever(qdrant_path=args.qdrant_path, collection_name=args.collection) as retriever:
        chunks = load_chunks(retriever, manifest)
        if len(chunks) != manifest.total_chunks:
            raise ValueError("Qdrant evidence does not match the manifest chunk count")
        if args.extract_to:
            facts = extract_candidates(chunks)
            args.extract_to.parent.mkdir(parents=True, exist_ok=True)
            args.extract_to.write_text(ScientificFacts(facts=facts).model_dump_json(indent=2) + "\n")
            print(f"Exported {len(facts)} candidate scientific facts for review.")
            return
        facts = ScientificFacts.model_validate_json(args.facts.read_text()).facts
        canonicalizer = EntityCanonicalizer(lambda names: list(retriever.dense_model.passage_embed(names)))
        rows = evidence_rows(facts, chunks, canonicalizer)
    with ScientificGraph(settings.neo4j_uri, settings.neo4j_user, settings.neo4j_password,
                         settings.neo4j_database) as graph:
        graph.initialize()
        graph.upsert_papers(paper_rows(manifest))
        graph.upsert_facts(rows)
    print(f"Submitted {len(manifest.papers)} papers and {len(rows)} source-grounded facts to Neo4j.")


if __name__ == "__main__":
    main()
