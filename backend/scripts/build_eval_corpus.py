"""Build and index the ~55-paper evaluation corpus (Transformer, Diffusion, Distractors)."""

from __future__ import annotations

import argparse
import gc
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.config import get_settings
from backend.app.evaluation.schemas import CorpusManifest, CorpusManifestEntry
from backend.app.rag.arxiv_client import ArxivClient, normalize_arxiv_id
from backend.app.rag.chunking import SectionAwareChunker
from backend.app.rag.ingestion import DoclingPDFIngestor
from backend.app.rag.retrieval import HybridRetriever
from backend.app.rag.s2_client import SemanticScholarClient, SemanticScholarRateLimitError

# 55 curated arXiv papers: 18 Transformer/LLM + 18 Diffusion + 19 Distractors
CURATED_CORPUS: dict[str, list[tuple[str, str]]] = {
    "transformer": [
        ("1706.03762", "Attention Is All You Need"),
        ("1810.04805", "BERT"),
        ("1910.10683", "T5"),
        ("1907.11692", "RoBERTa"),
        ("1906.08237", "XLNet"),
        ("1909.11942", "ALBERT"),
        ("2003.10555", "ELECTRA"),
        ("2005.14165", "GPT-3"),
        ("2005.11401", "RAG"),
        ("2101.03961", "Switch Transformers"),
        ("2106.09685", "LoRA"),
        ("2201.11903", "Chain-of-Thought Prompting"),
        ("2203.15556", "Chinchilla"),
        ("2205.14135", "FlashAttention"),
        ("2302.13971", "LLaMA"),
        ("2305.14314", "QLoRA"),
        ("2305.18290", "Direct Preference Optimization (DPO)"),
        ("2310.06825", "Mistral 7B"),
    ],
    "diffusion": [
        ("2006.11239", "DDPM"),
        ("2010.02502", "DDIM"),
        ("2011.13456", "Score SDE"),
        ("2102.09672", "Improved DDPM"),
        ("2105.05233", "Diffusion Models Beat GANs"),
        ("2112.10741", "GLIDE"),
        ("2112.10752", "Latent Diffusion Models (LDM)"),
        ("2205.11487", "Imagen"),
        ("2206.00364", "EDM"),
        ("2207.12598", "Classifier-Free Guidance"),
        ("2208.01618", "Textual Inversion"),
        ("2208.12242", "DreamBooth"),
        ("2209.03003", "Rectified Flow"),
        ("2210.02747", "Flow Matching"),
        ("2212.09748", "Diffusion Transformers (DiT)"),
        ("2302.05543", "ControlNet"),
        ("2303.01469", "Consistency Models"),
        ("2307.01952", "SDXL"),
    ],
    "distractor": [
        ("1312.5602", "DQN (Atari Deep RL)"),
        ("1502.03167", "Batch Normalization"),
        ("1505.04597", "U-Net"),
        ("1512.03385", "ResNet"),
        ("1602.05629", "FedAvg (Federated Learning)"),
        ("1609.02907", "Graph Convolutional Networks (GCN)"),
        ("1706.02216", "GraphSAGE"),
        ("1707.06347", "PPO (Proximal Policy Optimization)"),
        ("1710.10903", "Graph Attention Networks (GAT)"),
        ("1711.05101", "AdamW"),
        ("1712.01815", "AlphaZero"),
        ("1801.01290", "Soft Actor-Critic (SAC)"),
        ("1812.06127", "FedProx"),
        ("1908.07442", "TabNet"),
        ("2006.11477", "wav2vec 2.0"),
        ("2010.11929", "Vision Transformer (ViT)"),
        ("2103.00020", "CLIP"),
        ("2106.11959", "FT-Transformer (Tabular ML)"),
        ("2212.04356", "Whisper"),
    ],
}


def _write_manifest(
    resolved_manifest: Path,
    entries_by_id: dict[str, CorpusManifestEntry],
) -> CorpusManifest:
    entries = sorted(entries_by_id.values(), key=lambda e: (e.cluster, e.paper_id))
    cluster_counts: dict[str, int] = {}
    for entry in entries:
        cluster_counts[entry.cluster] = cluster_counts.get(entry.cluster, 0) + 1

    manifest = CorpusManifest(
        total_papers=len(entries),
        total_chunks=sum(e.chunk_count for e in entries),
        clusters=cluster_counts,
        papers=entries,
    )
    tmp_path = resolved_manifest.with_suffix(".json.tmp")
    tmp_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    tmp_path.replace(resolved_manifest)
    return manifest


def build_corpus(
    cluster: str = "all",
    limit: int | None = None,
    paper_ids: list[str] | None = None,
    recreate: bool = False,
    qdrant_path: Path | None = None,
    collection_name: str | None = None,
    manifest_path: Path | None = None,
    fetch_s2: bool = False,
    skip_errors: bool = True,
    skip_existing: bool = False,
    low_memory: bool = True,
    release_every: int = 8,
) -> CorpusManifest:
    """Download, parse, chunk, and index curated papers and save `corpus_manifest.json`."""
    logger = logging.getLogger("build_eval_corpus")
    if low_memory:
        try:
            import torch

            torch.set_num_threads(2)
        except Exception:
            pass
    settings = get_settings()
    resolved_manifest = Path(manifest_path or (settings.eval_dir / "corpus_manifest.json"))
    resolved_manifest.parent.mkdir(parents=True, exist_ok=True)

    id_to_cluster: dict[str, str] = {}
    ordered_targets: list[tuple[str, str, str]] = []
    for cl_name, items in CURATED_CORPUS.items():
        for pid, short_label in items:
            norm = normalize_arxiv_id(pid)
            id_to_cluster[norm] = cl_name
            if cluster == "all" or cluster == cl_name:
                ordered_targets.append((norm, short_label, cl_name))

    if paper_ids:
        requested = [normalize_arxiv_id(pid) for pid in paper_ids]
        ordered_targets = [
            (pid, pid, id_to_cluster.get(pid, "custom")) for pid in requested
        ]
    elif limit is not None and limit > 0:
        ordered_targets = ordered_targets[:limit]

    existing_entries: dict[str, CorpusManifestEntry] = {}
    if not recreate and resolved_manifest.is_file():
        try:
            prev = CorpusManifest.model_validate_json(resolved_manifest.read_text(encoding="utf-8"))
            existing_entries = {e.paper_id: e for e in prev.papers}
        except Exception:
            existing_entries = {}

    arxiv_client = ArxivClient()
    ingestor = DoclingPDFIngestor(low_memory=low_memory)
    chunker = SectionAwareChunker()
    s2_client = SemanticScholarClient() if fetch_s2 else None
    s2_rate_limited = False
    consecutive_s2_429 = 0
    uncached_parses = 0

    with HybridRetriever(qdrant_path=qdrant_path, collection_name=collection_name) as retriever:
        retriever.ensure_collection(recreate=recreate)

        for idx, (pid, label, cl_name) in enumerate(ordered_targets, start=1):
            print(f"[{idx}/{len(ordered_targets)}] ({cl_name}) {pid} - {label}")
            try:
                if skip_existing and not recreate:
                    expected = existing_entries.get(pid)
                    stored = retriever.count_paper_chunks(pid)
                    if expected and stored > 0 and stored == expected.chunk_count:
                        print(f"   -> Skipped (already indexed: {stored} chunks)")
                        continue
                    if expected and stored != expected.chunk_count:
                        print(f"   -> Rebuilding ({stored} indexed, {expected.chunk_count} in manifest)")

                paper = arxiv_client.fetch_metadata(pid)
                pdf_path = arxiv_client.download_pdf(paper)
                was_cached = ingestor._cache_file_path(paper.paper_id).is_file()
                parsed = ingestor.parse_pdf(pdf_path, paper=paper)
                if not was_cached:
                    uncached_parses += 1
                chunks = chunker.chunk_document(parsed, paper=paper)

                retriever.delete_paper_chunks(paper.paper_id)
                indexed = retriever.index_chunks(chunks)

                if s2_client is not None and not s2_rate_limited:
                    try:
                        s2_client.fetch_paper(paper.paper_id)
                        consecutive_s2_429 = 0
                    except SemanticScholarRateLimitError as s2_429:
                        consecutive_s2_429 += 1
                        if consecutive_s2_429 >= 2 and not s2_client.api_key:
                            s2_rate_limited = True
                            logger.warning(
                                "Semantic Scholar returned consecutive HTTP 429 rate limits (%s). "
                                "Disabling S2 enrichment for remaining papers so Qdrant indexing "
                                "continues without delay.",
                                s2_429,
                            )
                        else:
                            logger.warning("Semantic Scholar rate-limited %s; continuing.", pid)
                    except Exception as s2_exc:
                        logger.warning("Semantic Scholar lookup skipped for %s: %s", pid, s2_exc)

                existing_entries[paper.paper_id] = CorpusManifestEntry(
                    paper_id=paper.paper_id,
                    title=paper.title,
                    cluster=cl_name,
                    chunk_count=indexed,
                    total_pages=parsed.total_pages,
                    used_ocr=parsed.used_ocr,
                    arxiv_url=paper.arxiv_url,
                )
                _write_manifest(resolved_manifest, existing_entries)
                print(
                    f"   -> OK: {parsed.total_pages} pages, {indexed} chunks "
                    f"(OCR={parsed.used_ocr})"
                )
                del parsed, chunks
                gc.collect()
                if low_memory and release_every > 0 and uncached_parses >= release_every:
                    logger.info("Releasing Docling models to keep memory footprint low.")
                    ingestor.release_models()
                    uncached_parses = 0
            except Exception as exc:
                logger.error("Failed processing paper %s (%s): %s", pid, label, exc)
                gc.collect()
                if not skip_errors:
                    raise

    manifest = _write_manifest(resolved_manifest, existing_entries)
    print(
        f"\nSaved corpus manifest to {resolved_manifest} "
        f"({manifest.total_papers} papers, {manifest.total_chunks} chunks, clusters={manifest.clusters})"
    )
    return manifest


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(description="Build and index the 55-paper evaluation corpus.")
    parser.add_argument(
        "--cluster",
        choices=["all", "transformer", "diffusion", "distractor"],
        default="all",
        help="Index all clusters or one specific cluster.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Limit number of papers processed.")
    parser.add_argument(
        "--paper-ids",
        nargs="+",
        default=None,
        help="Optional explicit list of arXiv IDs to index instead of full curated list.",
    )
    parser.add_argument("--recreate", action="store_true", help="Recreate Qdrant collection from scratch.")
    parser.add_argument("--qdrant-path", type=Path, default=None, help="Override local Qdrant directory.")
    parser.add_argument("--collection", default=None, help="Override Qdrant collection name.")
    parser.add_argument("--manifest-path", type=Path, default=None, help="Override manifest output JSON path.")
    parser.add_argument("--fetch-s2", action="store_true", help="Also populate Semantic Scholar SQLite cache.")
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip re-indexing papers already present in Qdrant while updating the manifest.",
    )
    parser.add_argument(
        "--no-low-memory",
        action="store_true",
        help="Disable low-memory Docling batch=1 and periodic model release.",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Abort immediately on first paper failure instead of continuing.",
    )
    args = parser.parse_args()

    build_corpus(
        cluster=args.cluster,
        limit=args.limit,
        paper_ids=args.paper_ids,
        recreate=args.recreate,
        qdrant_path=args.qdrant_path,
        collection_name=args.collection,
        manifest_path=args.manifest_path,
        fetch_s2=args.fetch_s2,
        skip_errors=not args.fail_fast,
        skip_existing=args.skip_existing,
        low_memory=not args.no_low_memory,
    )


if __name__ == "__main__":
    main()

