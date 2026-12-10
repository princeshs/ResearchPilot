"""Semantic Scholar Graph API client with SQLite cache and exponential backoff."""

from __future__ import annotations

import logging
import re
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

import httpx

from backend.app.config import get_settings
from backend.app.rag.arxiv_client import normalize_arxiv_id
from backend.app.schemas import S2CitationRef, S2PaperRecord

logger = logging.getLogger(__name__)


class SemanticScholarRateLimitError(RuntimeError):
    """Raised when Semantic Scholar API rate-limits requests (HTTP 429)."""

S2_API_BASE: Final[str] = "https://api.semanticscholar.org/graph/v1"
S2_PAPER_FIELDS: Final[str] = (
    "paperId,externalIds,title,abstract,year,venue,authors,citationCount,"
    "referenceCount,url,citations.paperId,citations.externalIds,citations.title,"
    "citations.year,references.paperId,references.externalIds,references.title,references.year"
)
S2_SEARCH_FIELDS: Final[str] = (
    "paperId,externalIds,title,abstract,year,venue,authors,citationCount,referenceCount,url"
)
_ARXIV_BARE_RE = re.compile(r"^\d{4}\.\d{4,5}(?:v\d+)?$", re.IGNORECASE)
_RETRYABLE_STATUS_CODES: Final[frozenset[int]] = frozenset({429, 500, 502, 503, 504})


def normalize_s2_identifier(identifier: str) -> str:
    """Normalize arXiv IDs or prefixed identifiers into Semantic Scholar lookup keys."""
    cleaned = identifier.strip()
    if cleaned.upper().startswith("ARXIV:"):
        return f"ARXIV:{normalize_arxiv_id(cleaned[6:])}"
    if _ARXIV_BARE_RE.match(cleaned):
        return f"ARXIV:{normalize_arxiv_id(cleaned)}"
    return cleaned


class SemanticScholarClient:
    """Client for Semantic Scholar metadata and citation graphs with SQLite caching."""

    def __init__(
        self,
        cache_db_path: Path | str | None = None,
        api_key: str | None = None,
        min_request_interval_sec: float = 1.1,
        timeout_sec: float = 30.0,
    ) -> None:
        settings = get_settings()
        self.cache_db_path = Path(cache_db_path or settings.s2_cache_db_path)
        resolved_key = api_key if api_key is not None else settings.s2_api_key
        self.api_key = resolved_key.strip() if resolved_key else ""
        self.min_request_interval_sec = min_request_interval_sec
        self.timeout_sec = timeout_sec
        self._last_network_call_ts: float = 0.0

        self.cache_db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.cache_db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS s2_papers (
                    lookup_key TEXT PRIMARY KEY,
                    s2_paper_id TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    fetched_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def _respect_rate_limit(self) -> None:
        if self._last_network_call_ts > 0.0:
            elapsed = time.monotonic() - self._last_network_call_ts
            remaining = self.min_request_interval_sec - elapsed
            if remaining > 0:
                time.sleep(remaining)
        self._last_network_call_ts = time.monotonic()

    def _get_cached(self, lookup_key: str) -> S2PaperRecord | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT metadata_json FROM s2_papers WHERE lookup_key = ?",
                (lookup_key,),
            ).fetchone()
        if row is None:
            return None
        return S2PaperRecord.model_validate_json(row["metadata_json"])

    def _save_cached(self, lookup_key: str, record: S2PaperRecord) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        payload_json = record.model_dump_json()
        keys = {lookup_key, record.s2_paper_id}
        if record.arxiv_id:
            keys.add(f"ARXIV:{record.arxiv_id}")
        with self._connect() as conn:
            for key in keys:
                conn.execute(
                    """
                    INSERT INTO s2_papers (lookup_key, s2_paper_id, metadata_json, fetched_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(lookup_key) DO UPDATE SET
                        s2_paper_id = excluded.s2_paper_id,
                        metadata_json = excluded.metadata_json,
                        fetched_at = excluded.fetched_at
                    """,
                    (key, record.s2_paper_id, payload_json, now_iso),
                )
            conn.commit()

    def _http_get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        headers = {"User-Agent": "ResearchPilot/0.2"}
        if self.api_key:
            headers["x-api-key"] = self.api_key

        url = f"{S2_API_BASE}{path}"
        max_attempts = 5 if self.api_key else 2

        for attempt in range(1, max_attempts + 1):
            self._respect_rate_limit()
            try:
                with httpx.Client(timeout=self.timeout_sec, follow_redirects=True, headers=headers) as client:
                    response = client.get(url, params=params)
                    response.raise_for_status()
                    return dict(response.json())
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code
                if status not in _RETRYABLE_STATUS_CODES:
                    raise
                if attempt >= max_attempts:
                    if status == 429:
                        raise SemanticScholarRateLimitError(
                            f"Semantic Scholar HTTP 429 rate limit exceeded for {path} "
                            "(set S2_API_KEY in `.env` for higher rate limits)."
                        ) from exc
                    raise
                retry_after = exc.response.headers.get("Retry-After")
                delay = float(retry_after) if retry_after and retry_after.isdigit() else (2.0 * attempt)
                logger.warning(
                    "Semantic Scholar HTTP %d on %s (attempt %d/%d); retrying in %.1fs.",
                    status,
                    path,
                    attempt,
                    max_attempts,
                    delay,
                )
                time.sleep(min(delay, 30.0))
            except httpx.RequestError as exc:
                if attempt >= max_attempts:
                    raise
                delay = 2.0 * attempt
                logger.warning(
                    "Semantic Scholar network error on %s (%s); retrying in %.1fs.",
                    path,
                    exc,
                    delay,
                )
                time.sleep(delay)

        raise RuntimeError(f"Exhausted retries for Semantic Scholar endpoint {path}")

    @staticmethod
    def _parse_ref_list(raw_items: list[dict[str, Any]] | None) -> list[S2CitationRef]:
        refs: list[S2CitationRef] = []
        for item in raw_items or []:
            ext = item.get("externalIds") or {}
            raw_arxiv = ext.get("ArXiv")
            refs.append(
                S2CitationRef(
                    paper_id=item.get("paperId"),
                    arxiv_id=normalize_arxiv_id(raw_arxiv) if raw_arxiv else None,
                    doi=ext.get("DOI"),
                    title=(item.get("title") or "").strip(),
                    year=item.get("year"),
                )
            )
        return refs

    @classmethod
    def _parse_paper_record(cls, raw: dict[str, Any]) -> S2PaperRecord:
        ext = raw.get("externalIds") or {}
        raw_arxiv = ext.get("ArXiv")
        authors = [
            a["name"].strip()
            for a in (raw.get("authors") or [])
            if isinstance(a, dict) and a.get("name")
        ]
        return S2PaperRecord(
            s2_paper_id=raw["paperId"],
            arxiv_id=normalize_arxiv_id(raw_arxiv) if raw_arxiv else None,
            doi=ext.get("DOI"),
            title=(raw.get("title") or "Untitled").strip(),
            abstract=(raw.get("abstract") or "").strip(),
            year=raw.get("year"),
            venue=(raw.get("venue") or "").strip(),
            authors=authors,
            citation_count=int(raw.get("citationCount") or 0),
            reference_count=int(raw.get("referenceCount") or 0),
            citations=cls._parse_ref_list(raw.get("citations")),
            references=cls._parse_ref_list(raw.get("references")),
            url=(raw.get("url") or "").strip(),
        )

    def fetch_paper(
        self,
        identifier: str,
        force_refresh: bool = False,
    ) -> S2PaperRecord:
        """Fetch Semantic Scholar metadata + citations/references with SQLite caching."""
        lookup_key = normalize_s2_identifier(identifier)
        if not force_refresh:
            cached = self._get_cached(lookup_key)
            if cached is not None:
                logger.info("SQLite cache hit for Semantic Scholar paper: %s", lookup_key)
                return cached

        logger.info("Fetching Semantic Scholar metadata: %s", lookup_key)
        raw = self._http_get(f"/paper/{lookup_key}", params={"fields": S2_PAPER_FIELDS})
        record = self._parse_paper_record(raw)
        self._save_cached(lookup_key, record)
        return record

    def fetch_papers(
        self,
        identifiers: list[str],
        force_refresh: bool = False,
    ) -> list[S2PaperRecord]:
        """Fetch multiple Semantic Scholar papers sequentially with caching."""
        return [
            self.fetch_paper(identifier, force_refresh=force_refresh)
            for identifier in identifiers
        ]

    def search_papers(self, query: str, limit: int = 5) -> list[S2PaperRecord]:
        """Search Semantic Scholar papers by keyword query."""
        raw = self._http_get(
            "/paper/search",
            params={"query": query, "limit": limit, "fields": S2_SEARCH_FIELDS},
        )
        records: list[S2PaperRecord] = []
        for item in raw.get("data") or []:
            if item.get("paperId"):
                record = self._parse_paper_record(item)
                self._save_cached(record.s2_paper_id, record)
                records.append(record)
        return records

