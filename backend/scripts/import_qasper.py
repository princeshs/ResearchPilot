"""Import review candidates from the official QASPER v0.3 test archive."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tarfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.rag.retrieval import HybridRetriever
from backend.app.schemas import RetrievalMode

SOURCE = "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-test-and-evaluator-v0.3.tgz"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--paper-ids", nargs="+", required=True)
    parser.add_argument("--qdrant-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    archive_sha = hashlib.sha256(args.archive.read_bytes()).hexdigest()
    with tarfile.open(args.archive) as tar:
        source = tar.extractfile("qasper-test-v0.3.json")
        if source is None:
            raise ValueError("QASPER test JSON is missing")
        papers = json.load(source)

    records = []
    with HybridRetriever(qdrant_path=args.qdrant_path, qdrant_url="") as retriever:
        for paper_id in args.paper_ids:
            if not retriever.has_paper(paper_id):
                raise ValueError(f"QASPER paper {paper_id} is missing from the separate index")
            for question in papers[paper_id]["qas"]:
                answers = [
                    row["answer"] for row in question["answers"]
                    if not row["answer"]["unanswerable"] and row["answer"]["evidence"]
                ]
                if not answers:
                    continue
                answer = answers[0]
                reference = answer["free_form_answer"] or " ".join(answer["extractive_spans"])
                if not reference and answer["yes_no"] is not None:
                    reference = "Yes" if answer["yes_no"] else "No"
                if not reference:
                    continue
                chunks = {}
                for paragraph in answer["evidence"]:
                    for hit in retriever.search(
                        paragraph, mode=RetrievalMode.HYBRID, top_k=3, paper_ids=[paper_id],
                    ):
                        chunks[hit.chunk.chunk_id] = hit.chunk.model_dump()
                records.append({
                    "question_id": question["question_id"],
                    "question": question["question"],
                    "gold_answer": reference,
                    "gold_paper_ids": [paper_id],
                    "gold_chunk_ids": [],
                    "question_type": "single_paper",
                    "needs_chunk_verification": True,
                    "source": SOURCE,
                    "source_sha256": archive_sha,
                    "source_evidence": answer["evidence"],
                    "candidates": list(chunks.values()),
                })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(records, indent=2) + "\n")
    print(f"Imported {len(records)} official QASPER questions for evidence mapping.")


if __name__ == "__main__":
    main()
