"""arXiv metadata fetcher and PDF downloader with SQLite cache and exponential backoff."""

from __future__ import annotations

import logging
import re
import sqlite3
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Final

import httpx
from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from backend.app.config import get_settings
from backend.app.schemas import PaperMetadata

logger = logging.getLogger(__name__)

ARXIV_API_URL: Final[str] = "https://export.arxiv.org/api/query"
ATOM_NS: Final[dict[str, str]] = {
    "atom": "http://www.w3.org/2005/Atom",
    "arxiv": "http://arxiv.org/schemas/atom",
}
_VERSION_SUFFIX_RE = re.compile(r"v\d+$", re.IGNORECASE)
_RETRYABLE_STATUS_CODES: Final[frozenset[int]] = frozenset({429, 500, 502, 503, 504})


def normalize_arxiv_id(raw_id: str) -> str:
    """Strip URL prefixes and trailing version suffixes (e.g. '1706.03762v7' -> '1706.03762')."""
    cleaned = raw_id.strip()
    if "/abs/" in cleaned:
        cleaned = cleaned.split("/abs/")[-1]
    elif "/pdf/" in cleaned:
        cleaned = cleaned.split("/pdf/")[-1]
    cleaned = cleaned.removesuffix(".pdf")
    return _VERSION_SUFFIX_RE.sub("", cleaned)


def _is_retryable_http_error(exc: BaseException) -> bool:
    """Retry on transient network errors or rate-limit / server HTTP statuses."""
    if isinstance(exc, httpx.RequestError):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in _RETRYABLE_STATUS_CODES
    return False


class ArxivClient:
    """Client for fetching arXiv paper metadata and PDFs with local SQLite caching."""

    def __init__(
        self,
        papers_dir: Path | None = None,
        cache_db_path: Path | None = None,
        min_request_interval_sec: float = 3.0,
        timeout_sec: float = 30.0,
    ) -> None:
        settings = get_settings()
        self.papers_dir = Path(papers_dir or settings.papers_dir)
        self.cache_db_path = Path(cache_db_path or settings.cache_db_path)
        self.min_request_interval_sec = min_request_interval_sec
        self.timeout_sec = timeout_sec
        self._last_network_call_ts: float = 0.0

        self.papers_dir.mkdir(parents=True, exist_ok=True)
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
                CREATE TABLE IF NOT EXISTS arxiv_papers (
                    paper_id TEXT PRIMARY KEY,
                    metadata_json TEXT NOT NULL,
                    fetched_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def _respect_rate_limit(self) -> None:
        """Enforce polite delay between uncached live arXiv network requests."""
        if self._last_network_call_ts > 0.0:
            elapsed = time.monotonic() - self._last_network_call_ts
            remaining = self.min_request_interval_sec - elapsed
            if remaining > 0:
                time.sleep(remaining)
        self._last_network_call_ts = time.monotonic()

    def _get_cached_metadata(self, paper_id: str) -> PaperMetadata | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT metadata_json FROM arxiv_papers WHERE paper_id = ?",
                (paper_id,),
            ).fetchone()
        if row is None:
            return None
        return PaperMetadata.model_validate_json(row["metadata_json"])

    def _save_cached_metadata(self, paper: PaperMetadata) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO arxiv_papers (paper_id, metadata_json, fetched_at)
                VALUES (?, ?, ?)
                ON CONFLICT(paper_id) DO UPDATE SET
                    metadata_json = excluded.metadata_json,
                    fetched_at = excluded.fetched_at
                """,
                (paper.paper_id, paper.model_dump_json(), now_iso),
            )
            conn.commit()

    @retry(
        retry=retry_if_exception(_is_retryable_http_error),
        wait=wait_exponential(multiplier=1.5, min=2, max=30),
        stop=stop_after_attempt(4),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True,
    )
    def _http_get(self, url: str, params: dict[str, str] | None = None) -> httpx.Response:
        self._respect_rate_limit()
        headers = {"User-Agent": "ResearchPilot/0.1 (mailto:researchpilot@example.org)"}
        with httpx.Client(timeout=self.timeout_sec, follow_redirects=True, headers=headers) as client:
            response = client.get(url, params=params)
            response.raise_for_status()
            return response

    @staticmethod
    def _parse_atom_entries(xml_text: str) -> list[PaperMetadata]:
        root = ET.fromstring(xml_text)
        entries: list[PaperMetadata] = []
        for entry in root.findall("atom:entry", ATOM_NS):
            id_elem = entry.find("atom:id", ATOM_NS)
            title_elem = entry.find("atom:title", ATOM_NS)
            if id_elem is None or id_elem.text is None or title_elem is None or title_elem.text is None:
                continue

            paper_id = normalize_arxiv_id(id_elem.text)
            title = " ".join(title_elem.text.split())
            abstract_elem = entry.find("atom:summary", ATOM_NS)
            abstract = " ".join(abstract_elem.text.split()) if abstract_elem is not None and abstract_elem.text else ""

            published_elem = entry.find("atom:published", ATOM_NS)
            published = published_elem.text.strip() if published_elem is not None and published_elem.text else ""

            authors: list[str] = []
            for author_elem in entry.findall("atom:author", ATOM_NS):
                name_elem = author_elem.find("atom:name", ATOM_NS)
                if name_elem is not None and name_elem.text:
                    authors.append(" ".join(name_elem.text.split()))

            categories = [
                cat.attrib["term"]
                for cat in entry.findall("atom:category", ATOM_NS)
                if "term" in cat.attrib
            ]

            arxiv_url = f"https://arxiv.org/abs/{paper_id}"
            pdf_url = f"https://arxiv.org/pdf/{paper_id}.pdf"
            for link_elem in entry.findall("atom:link", ATOM_NS):
                if link_elem.attrib.get("title") == "pdf" and link_elem.attrib.get("href"):
                    pdf_url = link_elem.attrib["href"]
                    if not pdf_url.endswith(".pdf"):
                        pdf_url = f"{pdf_url}.pdf"

            entries.append(
                PaperMetadata(
                    paper_id=paper_id,
                    title=title,
                    authors=authors,
                    published=published,
                    abstract=abstract,
                    arxiv_url=arxiv_url,
                    pdf_url=pdf_url,
                    categories=categories,
                )
            )
        return entries

    @staticmethod
    def _is_valid_pdf(path: Path) -> bool:
        if not path.is_file() or path.stat().st_size < 1024:
            return False
        with path.open("rb") as fh:
            header = fh.read(5)
        return header == b"%PDF-"

    def fetch_metadata(self, paper_id: str, force_refresh: bool = False) -> PaperMetadata:
        """Fetch metadata for one arXiv ID, serving from SQLite cache when available."""
        canonical_id = normalize_arxiv_id(paper_id)
        if not force_refresh:
            cached = self._get_cached_metadata(canonical_id)
            if cached is not None:
                logger.info("SQLite cache hit for arXiv metadata: %s", canonical_id)
                return cached

        logger.info("Fetching arXiv metadata from API: %s", canonical_id)
        response = self._http_get(ARXIV_API_URL, params={"id_list": canonical_id, "max_results": "1"})
        entries = self._parse_atom_entries(response.text)
        if not entries:
            raise ValueError(f"No arXiv entry found for ID '{canonical_id}'.")

        paper = entries[0]
        self._save_cached_metadata(paper)
        return paper

    def download_pdf(self, paper: PaperMetadata, force_download: bool = False) -> Path:
        """Download paper PDF into `papers_dir/{paper_id}.pdf` if not already cached locally."""
        target_path = self.papers_dir / f"{paper.paper_id}.pdf"
        if not force_download and self._is_valid_pdf(target_path):
            logger.info("Using local PDF on disk: %s", target_path)
            paper.pdf_path = str(target_path)
            self._save_cached_metadata(paper)
            return target_path

        logger.info("Downloading PDF for %s from %s", paper.paper_id, paper.pdf_url)
        response = self._http_get(paper.pdf_url)
        content = response.content
        if not content.startswith(b"%PDF-"):
            raise ValueError(
                f"Downloaded response for {paper.paper_id} from {paper.pdf_url} is not a valid PDF."
            )

        tmp_path = target_path.with_suffix(".pdf.tmp")
        tmp_path.write_bytes(content)
        tmp_path.replace(target_path)

        paper.pdf_path = str(target_path)
        self._save_cached_metadata(paper)
        return target_path

    def fetch_papers(
        self,
        paper_ids: list[str],
        download_pdfs: bool = True,
        force_refresh: bool = False,
    ) -> list[PaperMetadata]:
        """Fetch metadata (and optionally download PDFs) for a list of arXiv IDs."""
        papers: list[PaperMetadata] = []
        for raw_id in paper_ids:
            paper = self.fetch_metadata(raw_id, force_refresh=force_refresh)
            if download_pdfs:
                self.download_pdf(paper, force_download=force_refresh)
            papers.append(paper)
        return papers

    def search_papers(self, query: str, max_results: int = 5) -> list[PaperMetadata]:
        """Search arXiv API by query string and cache returned entries."""
        response = self._http_get(
            ARXIV_API_URL,
            params={
                "search_query": query,
                "start": "0",
                "max_results": str(max_results),
            },
        )
        entries = self._parse_atom_entries(response.text)
        for paper in entries:
            self._save_cached_metadata(paper)
        return entries

