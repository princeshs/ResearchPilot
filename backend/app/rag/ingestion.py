"""Structure-preserving academic PDF ingestion powered by Docling."""

from __future__ import annotations

import gc
import logging
import re
from pathlib import Path

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.types.doc import DoclingDocument
from docling_core.types.doc.labels import DocItemLabel

from backend.app.config import get_settings
from backend.app.schemas import PaperMetadata, ParsedDocument, ParsedPage

logger = logging.getLogger(__name__)

_MULTI_BLANK_LINES_RE = re.compile(r"\n{3,}")


class DoclingPDFIngestor:
    """Parse academic PDFs with Docling into page-attributed Markdown with OCR fallback."""

    def __init__(
        self,
        min_chars_per_page: int | None = None,
        use_fast_table_mode: bool = True,
        enable_formula_enrichment: bool = False,
        parsed_dir: Path | str | None = None,
        use_cache: bool = True,
        low_memory: bool = True,
    ) -> None:
        settings = get_settings()
        self.min_chars_per_page = (
            min_chars_per_page if min_chars_per_page is not None else settings.min_chars_per_page
        )
        self.use_fast_table_mode = use_fast_table_mode
        self.enable_formula_enrichment = enable_formula_enrichment
        self.parsed_dir = Path(parsed_dir or settings.parsed_dir)
        self.use_cache = use_cache
        self.low_memory = low_memory
        if self.use_cache:
            self.parsed_dir.mkdir(parents=True, exist_ok=True)
        self._native_converter: DocumentConverter | None = None
        self._ocr_converter: DocumentConverter | None = None

    def _build_converter(self, do_ocr: bool) -> DocumentConverter:
        pipeline_options = PdfPipelineOptions(
            do_ocr=do_ocr,
            do_table_structure=True,
            do_formula_enrichment=self.enable_formula_enrichment,
        )
        if self.use_fast_table_mode:
            pipeline_options.table_structure_options.mode = TableFormerMode.FAST
        if self.low_memory:
            # Keep memory footprint bounded on CPU-only laptops (avoid 4x4 page image queues).
            pipeline_options.layout_batch_size = 1
            pipeline_options.table_batch_size = 1
            pipeline_options.ocr_batch_size = 1
            pipeline_options.queue_max_size = 8

        return DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
            }
        )

    def release_models(self) -> None:
        """Release cached Docling converter weights and trigger garbage collection."""
        self._native_converter = None
        self._ocr_converter = None
        gc.collect()

    def _get_converter(self, do_ocr: bool) -> DocumentConverter:
        if do_ocr:
            if self._ocr_converter is None:
                self._ocr_converter = self._build_converter(do_ocr=True)
            return self._ocr_converter
        if self._native_converter is None:
            self._native_converter = self._build_converter(do_ocr=False)
        return self._native_converter

    @staticmethod
    def _backfill_formula_text(doc: DoclingDocument) -> None:
        """Preserve extracted formula glyphs when CodeFormula enrichment is disabled.

        Without `do_formula_enrichment=True`, Docling leaves `item.text` empty on
        `FORMULA` items (emitting `<!-- formula-not-decoded -->` in Markdown) even
        when the native PDF text layer is present in `item.orig`.
        """
        for item in doc.texts:
            if item.label == DocItemLabel.FORMULA and not item.text.strip():
                raw_formula = getattr(item, "orig", "").strip()
                if raw_formula:
                    item.text = raw_formula

    @staticmethod
    def _extract_pages(doc: DoclingDocument) -> tuple[list[ParsedPage], str, int, float]:
        page_numbers = sorted(doc.pages.keys()) if doc.pages else [1]
        pages: list[ParsedPage] = []

        for page_no in page_numbers:
            raw_md = doc.export_to_markdown(page_no=page_no, image_placeholder="")
            clean_md = _MULTI_BLANK_LINES_RE.sub("\n\n", raw_md).strip()
            char_count = len(clean_md)
            pages.append(
                ParsedPage(
                    page_number=page_no,
                    markdown=clean_md,
                    char_count=char_count,
                )
            )

        total_pages = max(len(pages), 1)
        total_chars = sum(p.char_count for p in pages)
        avg_chars_per_page = total_chars / total_pages
        full_markdown = "\n\n".join(p.markdown for p in pages if p.markdown)
        return pages, full_markdown, total_chars, avg_chars_per_page

    def _is_low_density(self, pages: list[ParsedPage], avg_chars_per_page: float) -> bool:
        if not pages:
            return True
        if avg_chars_per_page < self.min_chars_per_page:
            return True
        sparse_pages = sum(1 for page in pages if page.char_count < self.min_chars_per_page)
        return (sparse_pages / len(pages)) > 0.5

    def _cache_file_path(self, paper_id: str) -> Path:
        safe_id = re.sub(r"[^A-Za-z0-9._-]", "_", paper_id)
        return self.parsed_dir / f"{safe_id}.json"

    def parse_pdf(
        self,
        pdf_path: str | Path,
        paper: PaperMetadata | None = None,
        force_reparse: bool = False,
    ) -> ParsedDocument:
        """Convert a PDF file to page-annotated Markdown with caching and OCR fallback."""
        resolved_path = Path(pdf_path)
        if not resolved_path.is_file():
            raise FileNotFoundError(f"PDF file not found: {resolved_path}")
        if resolved_path.stat().st_size == 0:
            raise ValueError(f"PDF file is empty (0 bytes): {resolved_path}")

        paper_id = paper.paper_id if paper else resolved_path.stem
        title = paper.title if paper else resolved_path.stem
        cache_path = self._cache_file_path(paper_id)

        if self.use_cache and not force_reparse and cache_path.is_file():
            try:
                cached_doc = ParsedDocument.model_validate_json(
                    cache_path.read_text(encoding="utf-8")
                )
                if paper and cached_doc.title != paper.title:
                    cached_doc.title = paper.title
                logger.info("ParsedDocument cache hit for '%s': %s", paper_id, cache_path)
                return cached_doc
            except Exception as exc:
                logger.warning(
                    "Failed to load cached ParsedDocument at %s (%s); re-parsing PDF.",
                    cache_path,
                    exc,
                )

        logger.info("Parsing PDF with Docling (native text/layout): %s", resolved_path)
        result = self._get_converter(do_ocr=False).convert(resolved_path)
        doc = result.document
        self._backfill_formula_text(doc)

        pages, full_markdown, total_chars, avg_chars_per_page = self._extract_pages(doc)
        del result, doc
        gc.collect()
        used_ocr = False
        low_text_density = self._is_low_density(pages, avg_chars_per_page)

        if low_text_density:
            logger.warning(
                "Low text density detected for '%s' (avg %.1f chars/page < threshold %d). "
                "Triggering Docling OCR fallback.",
                paper_id,
                avg_chars_per_page,
                self.min_chars_per_page,
            )
            ocr_result = self._get_converter(do_ocr=True).convert(resolved_path)
            ocr_doc = ocr_result.document
            self._backfill_formula_text(ocr_doc)
            ocr_pages, ocr_full_md, ocr_total_chars, ocr_avg_chars = self._extract_pages(ocr_doc)
            del ocr_result, ocr_doc
            gc.collect()

            if ocr_total_chars >= total_chars:
                pages = ocr_pages
                full_markdown = ocr_full_md
                total_chars = ocr_total_chars
                avg_chars_per_page = ocr_avg_chars
                used_ocr = True

            low_text_density = self._is_low_density(pages, avg_chars_per_page)
            if low_text_density:
                logger.warning(
                    "PDF '%s' remains low text density even after OCR (avg %.1f chars/page). "
                    "The document may be scanned at low resolution or corrupted.",
                    paper_id,
                    avg_chars_per_page,
                )

        parsed_doc = ParsedDocument(
            paper_id=paper_id,
            title=title,
            total_pages=max(len(pages), 1),
            total_chars=total_chars,
            avg_chars_per_page=round(avg_chars_per_page, 2),
            used_ocr=used_ocr,
            low_text_density=low_text_density,
            pages=pages,
            full_markdown=full_markdown,
        )

        if self.use_cache:
            self.parsed_dir.mkdir(parents=True, exist_ok=True)
            tmp_path = cache_path.with_suffix(".json.tmp")
            tmp_path.write_text(parsed_doc.model_dump_json(indent=2), encoding="utf-8")
            tmp_path.replace(cache_path)
            logger.info("Cached ParsedDocument for '%s' at %s", paper_id, cache_path)

        return parsed_doc

