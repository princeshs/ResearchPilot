"""Unified Qdrant hybrid retrieval (dense + BM25 + RRF) and Cross-Encoder reranking."""

from __future__ import annotations

import logging
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from fastembed import SparseTextEmbedding, TextEmbedding
from qdrant_client import QdrantClient, models
from sentence_transformers import CrossEncoder

from backend.app.config import get_settings
from backend.app.schemas import DocumentChunk, RetrievalMode, RetrievalResult

logger = logging.getLogger(__name__)

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "bm25"


def _deterministic_point_id(chunk_id: str) -> str:
    """Derive a stable UUID string from `chunk_id` so Qdrant upserts are idempotent."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"researchpilot:{chunk_id}"))


class HybridRetriever:
    """Qdrant-backed retriever supporting `vector_only`, `hybrid` (RRF), and `hybrid_rerank`."""

    def __init__(
        self,
        qdrant_path: Path | str | None = None,
        qdrant_url: str | None = None,
        qdrant_api_key: str | None = None,
        collection_name: str | None = None,
        dense_model_name: str | None = None,
        sparse_model_name: str | None = None,
        reranker_model_name: str | None = None,
        reranker_max_length: int | None = None,
        reranker_min_score: float | None = None,
    ) -> None:
        settings = get_settings()
        self.qdrant_url = qdrant_url if qdrant_url is not None else settings.qdrant_url
        self.qdrant_api_key = qdrant_api_key if qdrant_api_key is not None else settings.qdrant_api_key
        self.qdrant_path = Path(qdrant_path or settings.qdrant_path)
        self.collection_name = collection_name or settings.qdrant_collection
        self.dense_model_name = dense_model_name or settings.dense_model_name
        self.sparse_model_name = sparse_model_name or settings.sparse_model_name
        self.reranker_model_name = reranker_model_name or settings.reranker_model_name
        self.reranker_max_length = (
            reranker_max_length
            if reranker_max_length is not None
            else settings.reranker_max_length
        )
        self.reranker_min_score = (
            reranker_min_score
            if reranker_min_score is not None
            else settings.reranker_min_score
        )

        if self.qdrant_url and self.qdrant_url.strip():
            logger.info("Connecting to Qdrant server: %s", self.qdrant_url)
            self.client = QdrantClient(
                url=self.qdrant_url.strip(),
                api_key=self.qdrant_api_key.strip() if self.qdrant_api_key else None,
            )
        else:
            self.qdrant_path.mkdir(parents=True, exist_ok=True)
            logger.info("Using local embedded Qdrant storage at: %s", self.qdrant_path)
            try:
                self.client = QdrantClient(path=str(self.qdrant_path))
            except RuntimeError as exc:
                if "already accessed by another instance" in str(exc):
                    raise RuntimeError(
                        f"Local Qdrant path '{self.qdrant_path}' is locked by another running process "
                        "(e.g. `uvicorn`). Stop the other process, pass a separate `--qdrant-path`, "
                        "or configure `QDRANT_URL`."
                    ) from exc
                raise

        self._dense_model: TextEmbedding | None = None
        self._sparse_model: SparseTextEmbedding | None = None
        self._reranker: CrossEncoder | None = None

    def close(self) -> None:
        """Close the underlying Qdrant client cleanly."""
        self.client.close()

    def __enter__(self) -> HybridRetriever:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    @property
    def dense_model(self) -> TextEmbedding:
        if self._dense_model is None:
            logger.info("Loading dense embedding model: %s", self.dense_model_name)
            self._dense_model = TextEmbedding(model_name=self.dense_model_name)
        return self._dense_model

    @property
    def sparse_model(self) -> SparseTextEmbedding:
        if self._sparse_model is None:
            logger.info("Loading sparse BM25 model: %s", self.sparse_model_name)
            self._sparse_model = SparseTextEmbedding(model_name=self.sparse_model_name)
        return self._sparse_model

    @property
    def reranker(self) -> CrossEncoder:
        if self._reranker is None:
            logger.info(
                "Loading Cross-Encoder reranker: %s (max_length=%d)",
                self.reranker_model_name,
                self.reranker_max_length,
            )
            self._reranker = CrossEncoder(
                self.reranker_model_name,
                max_length=self.reranker_max_length,
            )
        return self._reranker

    def _dense_embedding_dim(self) -> int:
        try:
            return int(TextEmbedding.get_embedding_size(self.dense_model_name))
        except Exception:
            sample = next(iter(self.dense_model.passage_embed(["dimension check"])))
            return len(sample)

    def ensure_collection(self, recreate: bool = False) -> None:
        """Create the unified dense + BM25 Qdrant collection if it does not exist."""
        exists = self.client.collection_exists(self.collection_name)
        if exists and recreate:
            logger.info("Recreating existing Qdrant collection: %s", self.collection_name)
            self.client.delete_collection(self.collection_name)
            exists = False

        if not exists:
            dense_dim = self._dense_embedding_dim()
            logger.info(
                "Creating Qdrant collection '%s' (dense dim=%d, sparse='%s' with IDF).",
                self.collection_name,
                dense_dim,
                SPARSE_VECTOR_NAME,
            )
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config={
                    DENSE_VECTOR_NAME: models.VectorParams(
                        size=dense_dim,
                        distance=models.Distance.COSINE,
                    )
                },
                sparse_vectors_config={
                    SPARSE_VECTOR_NAME: models.SparseVectorParams(
                        modifier=models.Modifier.IDF,
                    )
                },
            )

    def count_chunks(self) -> int:
        """Return number of indexed chunk points in the collection."""
        if not self.client.collection_exists(self.collection_name):
            return 0
        return int(self.client.count(collection_name=self.collection_name, exact=True).count)

    def has_paper(self, paper_id: str) -> bool:
        """Return True if at least one chunk for `paper_id` is indexed in Qdrant."""
        return self.count_paper_chunks(paper_id) > 0

    def count_paper_chunks(self, paper_id: str) -> int:
        """Return the exact number of indexed points for a paper."""
        if not self.client.collection_exists(self.collection_name):
            return 0
        res = self.client.count(
            collection_name=self.collection_name,
            count_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="paper_id",
                        match=models.MatchValue(value=paper_id),
                    )
                ]
            ),
            exact=True,
        )
        return int(res.count)

    def delete_paper_chunks(self, paper_id: str) -> None:
        """Delete all indexed chunks belonging to `paper_id`."""
        if not self.client.collection_exists(self.collection_name):
            return
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="paper_id",
                            match=models.MatchValue(value=paper_id),
                        )
                    ]
                )
            ),
        )

    def index_chunks(self, chunks: Sequence[DocumentChunk], batch_size: int = 32) -> int:
        """Embed and upsert `DocumentChunk` records with both dense and BM25 vectors."""
        if not chunks:
            return 0

        self.ensure_collection(recreate=False)
        indexed = 0

        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            texts = [chunk.text for chunk in batch]

            dense_vectors = list(self.dense_model.passage_embed(texts))
            sparse_vectors = list(self.sparse_model.passage_embed(texts))

            points: list[models.PointStruct] = []
            for chunk, dense_vec, sparse_vec in zip(batch, dense_vectors, sparse_vectors):
                points.append(
                    models.PointStruct(
                        id=_deterministic_point_id(chunk.chunk_id),
                        vector={
                            DENSE_VECTOR_NAME: dense_vec.tolist(),
                            SPARSE_VECTOR_NAME: models.SparseVector(
                                indices=sparse_vec.indices.tolist(),
                                values=sparse_vec.values.tolist(),
                            ),
                        },
                        payload=chunk.model_dump(),
                    )
                )

            self.client.upsert(collection_name=self.collection_name, points=points)
            indexed += len(points)

        logger.info("Indexed %d chunks into collection '%s'.", indexed, self.collection_name)
        return indexed

    @staticmethod
    def _build_paper_filter(paper_ids: Sequence[str] | None) -> models.Filter | None:
        if not paper_ids:
            return None
        return models.Filter(
            must=[
                models.FieldCondition(
                    key="paper_id",
                    match=models.MatchAny(any=list(paper_ids)),
                )
            ]
        )

    def _embed_dense_query(self, query: str) -> list[float]:
        return next(iter(self.dense_model.query_embed(query))).tolist()

    def _embed_sparse_query(self, query: str) -> models.SparseVector:
        sparse = next(iter(self.sparse_model.query_embed(query)))
        return models.SparseVector(
            indices=sparse.indices.tolist(),
            values=sparse.values.tolist(),
        )

    def _query_dense(
        self,
        query: str,
        limit: int,
        query_filter: models.Filter | None,
    ) -> list[models.ScoredPoint]:
        dense_query = self._embed_dense_query(query)
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=dense_query,
            using=DENSE_VECTOR_NAME,
            query_filter=query_filter,
            limit=limit,
            with_payload=True,
        )
        return list(response.points)

    def _query_hybrid_rrf(
        self,
        query: str,
        limit: int,
        candidate_k: int,
        query_filter: models.Filter | None,
    ) -> list[models.ScoredPoint]:
        dense_query = self._embed_dense_query(query)
        sparse_query = self._embed_sparse_query(query)
        prefetch_limit = max(candidate_k, limit)

        response = self.client.query_points(
            collection_name=self.collection_name,
            prefetch=[
                models.Prefetch(
                    query=dense_query,
                    using=DENSE_VECTOR_NAME,
                    limit=prefetch_limit,
                    filter=query_filter,
                ),
                models.Prefetch(
                    query=sparse_query,
                    using=SPARSE_VECTOR_NAME,
                    limit=prefetch_limit,
                    filter=query_filter,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit,
            with_payload=True,
        )
        return list(response.points)

    def search(
        self,
        query: str,
        top_k: int = 5,
        mode: RetrievalMode | str = RetrievalMode.HYBRID_RERANK,
        candidate_k: int = 25,
        paper_ids: Sequence[str] | None = None,
        min_rerank_score: float | None = None,
        enforce_threshold: bool = True,
        graph_candidates: Callable[[str, Sequence[str]], list[str]] | None = None,
    ) -> list[RetrievalResult]:
        """Search indexed chunks under `vector_only`, `hybrid`, or `hybrid_rerank`."""
        active_mode = RetrievalMode(mode)
        if top_k <= 0:
            raise ValueError("top_k must be positive.")
        if not self.client.collection_exists(self.collection_name):
            raise RuntimeError(
                f"Qdrant collection '{self.collection_name}' does not exist yet. Index chunks first."
            )

        query_filter = self._build_paper_filter(paper_ids)

        if active_mode == RetrievalMode.VECTOR_ONLY:
            points = self._query_dense(query, limit=top_k, query_filter=query_filter)
            return [
                RetrievalResult(
                    chunk=DocumentChunk.model_validate(pt.payload),
                    score=float(pt.score),
                    mode=active_mode,
                    rank=idx,
                    retrieval_score=float(pt.score),
                    rerank_score=None,
                )
                for idx, pt in enumerate(points, start=1)
                if pt.payload is not None
            ]

        if active_mode == RetrievalMode.HYBRID:
            points = self._query_hybrid_rrf(
                query,
                limit=top_k,
                candidate_k=candidate_k,
                query_filter=query_filter,
            )
            return [
                RetrievalResult(
                    chunk=DocumentChunk.model_validate(pt.payload),
                    score=float(pt.score),
                    mode=active_mode,
                    rank=idx,
                    retrieval_score=float(pt.score),
                    rerank_score=None,
                )
                for idx, pt in enumerate(points, start=1)
                if pt.payload is not None
            ]

        # HYBRID_RERANK: Prefetch via RRF, then re-score with the Cross-Encoder.
        candidates = self._query_hybrid_rrf(
            query,
            limit=max(candidate_k, top_k),
            candidate_k=candidate_k,
            query_filter=query_filter,
        )
        evidence = {
            pt.id: (DocumentChunk.model_validate(pt.payload), float(pt.score))
            for pt in candidates if pt.payload is not None
        }
        if graph_candidates is not None:
            seed_ids = list(dict.fromkeys(chunk.paper_id for chunk, _ in evidence.values()))[:5]
            graph_ids = graph_candidates(query, seed_ids)
            extra_ids = list(dict.fromkeys(_deterministic_point_id(cid) for cid in graph_ids))
            extra_ids = [pid for pid in extra_ids if pid not in evidence][:candidate_k]
            if extra_ids:
                for point in self.client.retrieve(self.collection_name, extra_ids, with_payload=True):
                    if point.payload:
                        chunk = DocumentChunk.model_validate(point.payload)
                        if not paper_ids or chunk.paper_id in paper_ids:
                            evidence[point.id] = (chunk, None)
        if not evidence:
            return []

        rerank_scores = self.reranker.predict([(query, chunk.text) for chunk, _ in evidence.values()])
        scored = [
            (chunk, rrf_score, float(rr_score))
            for (chunk, rrf_score), rr_score in zip(evidence.values(), rerank_scores, strict=True)
        ]
        scored.sort(key=lambda item: item[2], reverse=True)

        threshold = self.reranker_min_score if min_rerank_score is None else min_rerank_score
        if enforce_threshold and threshold is not None:
            filtered = [item for item in scored if item[2] >= threshold]
            if not filtered:
                top_seen = scored[0][2] if scored else float("-inf")
                logger.warning(
                    "Reranker abstained: all %d candidate(s) scored below reranker_min_score=%.2f "
                    "(max=%.3f) for query %r.",
                    len(scored),
                    threshold,
                    top_seen,
                    query[:80],
                )
                return []
            scored = filtered

        return [
            RetrievalResult(
                chunk=chunk,
                score=rr_score,
                mode=active_mode,
                rank=idx,
                retrieval_score=rrf_score,
                rerank_score=rr_score,
            )
            for idx, (chunk, rrf_score, rr_score) in enumerate(scored[:top_k], start=1)
        ]

