"""Section-aware, token-bounded chunking aligned with the 512-token Cross-Encoder limit."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

import tiktoken
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from backend.app.config import get_settings
from backend.app.schemas import DocumentChunk, PaperMetadata, ParsedDocument

logger = logging.getLogger(__name__)

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass(slots=True)
class _AtomicBlock:
    """An indivisible (or safely sub-split) Markdown block tagged with page & section."""

    section: str
    page_number: int
    text: str
    token_count: int
    is_heading: bool = False


class SectionAwareChunker:
    """Split parsed Markdown by section headings into 300-400 token chunks with overlap."""

    def __init__(
        self,
        min_tokens: int | None = None,
        target_tokens: int | None = None,
        max_tokens: int | None = None,
        overlap_tokens: int | None = None,
        merge_trailing_threshold: int | None = None,
        tokenizer_model_name: str | None = None,
    ) -> None:
        settings = get_settings()
        self.min_tokens = min_tokens if min_tokens is not None else settings.chunk_min_tokens
        self.target_tokens = target_tokens if target_tokens is not None else settings.chunk_target_tokens
        self.max_tokens = max_tokens if max_tokens is not None else settings.chunk_max_tokens
        self.overlap_tokens = (
            overlap_tokens if overlap_tokens is not None else settings.chunk_overlap_tokens
        )
        self.merge_trailing_threshold = (
            merge_trailing_threshold
            if merge_trailing_threshold is not None
            else settings.chunk_merge_trailing_threshold
        )
        self.tokenizer_model_name = tokenizer_model_name or settings.reranker_model_name

        if not (50 <= self.min_tokens <= self.target_tokens <= self.max_tokens <= 480):
            raise ValueError(
                f"Invalid chunk token bounds: min={self.min_tokens}, target={self.target_tokens}, "
                f"max={self.max_tokens}. Must keep chunks safely below the 512-token reranker cap."
            )

        self._hf_tokenizer: PreTrainedTokenizerBase | None = None
        self._tiktoken_enc: tiktoken.Encoding | None = None
        self._init_tokenizer()

    def _init_tokenizer(self) -> None:
        try:
            self._hf_tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_model_name)
            # Measure arbitrarily long raw blocks cleanly before splitting down to <= max_tokens (400).
            self._hf_tokenizer.model_max_length = 100_000
            logger.info("Chunker initialized HuggingFace tokenizer: %s", self.tokenizer_model_name)
        except Exception as exc:
            logger.warning(
                "Could not load HF tokenizer '%s' (%s); falling back to tiktoken cl100k_base.",
                self.tokenizer_model_name,
                exc,
            )
            self._tiktoken_enc = tiktoken.get_encoding("cl100k_base")

    def count_tokens(self, text: str) -> int:
        """Count tokens using the Cross-Encoder's WordPiece tokenizer (or tiktoken fallback)."""
        if not text:
            return 0
        if self._hf_tokenizer is not None:
            return len(self._hf_tokenizer.encode(text, add_special_tokens=False))
        assert self._tiktoken_enc is not None
        return len(self._tiktoken_enc.encode(text))

    def _encode(self, text: str) -> list[int]:
        if self._hf_tokenizer is not None:
            return self._hf_tokenizer.encode(text, add_special_tokens=False)
        assert self._tiktoken_enc is not None
        return self._tiktoken_enc.encode(text)

    def _decode(self, token_ids: list[int]) -> str:
        if self._hf_tokenizer is not None:
            return self._hf_tokenizer.decode(token_ids, skip_special_tokens=True).strip()
        assert self._tiktoken_enc is not None
        return self._tiktoken_enc.decode(token_ids).strip()

    def _tail_overlap_text(self, text: str, max_overlap: int) -> str:
        """Extract roughly `max_overlap` trailing tokens snapped cleanly to word boundaries."""
        if max_overlap <= 0 or not text:
            return ""
        words = text.split()
        if not words:
            return ""

        selected: list[str] = []
        for word in reversed(words):
            candidate = " ".join([word, *selected])
            if self.count_tokens(candidate) > max_overlap:
                break
            selected.insert(0, word)

        if selected:
            return " ".join(selected)

        token_ids = self._encode(text)
        return self._decode(token_ids[-max_overlap:])

    def _trim_to_max_tokens(self, text: str, limit: int) -> str:
        """Ensure text never exceeds `limit` tokens after joins/decoding."""
        if self.count_tokens(text) <= limit:
            return text
        token_ids = self._encode(text)[:limit]
        trimmed = self._decode(token_ids)
        while trimmed and self.count_tokens(trimmed) > limit:
            token_ids = token_ids[:-1]
            trimmed = self._decode(token_ids)
        return trimmed

    @staticmethod
    def _split_page_into_markdown_blocks(page_markdown: str) -> list[str]:
        """Group lines into coherent Markdown blocks (headings, tables, math, code, paragraphs)."""
        blocks: list[str] = []
        buffer: list[str] = []
        in_fenced_code = False
        in_display_math = False

        def flush() -> None:
            nonlocal buffer
            content = "\n".join(buffer).strip()
            if content:
                blocks.append(content)
            buffer = []

        for line in page_markdown.splitlines():
            stripped = line.strip()

            if stripped.startswith("```"):
                if not in_fenced_code:
                    flush()
                    in_fenced_code = True
                    buffer.append(line)
                else:
                    buffer.append(line)
                    in_fenced_code = False
                    flush()
                continue

            if in_fenced_code:
                buffer.append(line)
                continue

            if stripped == "$$":
                if not in_display_math:
                    flush()
                    in_display_math = True
                    buffer.append(line)
                else:
                    buffer.append(line)
                    in_display_math = False
                    flush()
                continue

            if in_display_math:
                buffer.append(line)
                continue

            if not stripped:
                flush()
                continue

            if _HEADING_RE.match(stripped):
                flush()
                blocks.append(stripped)
                continue

            # Keep Markdown table rows contiguous in one block.
            if stripped.startswith("|") and buffer and not buffer[-1].lstrip().startswith("|"):
                flush()
            elif not stripped.startswith("|") and buffer and buffer[-1].lstrip().startswith("|"):
                flush()

            buffer.append(line)

        flush()
        return blocks

    def _split_oversized_block(
        self,
        section: str,
        page_number: int,
        text: str,
        max_block_tokens: int | None = None,
    ) -> list[_AtomicBlock]:
        """Split a single block exceeding `max_block_tokens` cleanly along tables/sentences/tokens."""
        limit = max_block_tokens if max_block_tokens is not None else self.max_tokens
        if self.count_tokens(text) <= limit:
            return [
                _AtomicBlock(
                    section=section,
                    page_number=page_number,
                    text=text,
                    token_count=self.count_tokens(text),
                )
            ]

        lines = text.splitlines()
        # Preserve Markdown table header + separator across row splits when possible.
        if (
            len(lines) >= 3
            and lines[0].lstrip().startswith("|")
            and lines[1].lstrip().startswith("|")
            and "---" in lines[1]
        ):
            header = "\n".join(lines[:2])
            header_tokens = self.count_tokens(header)
            row_chunks: list[_AtomicBlock] = []
            current_rows: list[str] = [header] if header_tokens < limit - 40 else []

            for row in lines[2:]:
                candidate = "\n".join([*current_rows, row])
                if current_rows and self.count_tokens(candidate) > limit:
                    chunk_text = self._trim_to_max_tokens("\n".join(current_rows), limit)
                    row_chunks.append(
                        _AtomicBlock(
                            section=section,
                            page_number=page_number,
                            text=chunk_text,
                            token_count=self.count_tokens(chunk_text),
                        )
                    )
                    current_rows = [header, row] if header_tokens < limit - 40 else [row]
                else:
                    current_rows.append(row)

            if current_rows:
                final_text = self._trim_to_max_tokens("\n".join(current_rows), limit)
                row_chunks.append(
                    _AtomicBlock(
                        section=section,
                        page_number=page_number,
                        text=final_text,
                        token_count=self.count_tokens(final_text),
                    )
                )
            return row_chunks

        # Split prose on sentence boundaries first.
        sentences = _SENTENCE_SPLIT_RE.split(text)
        pieces: list[_AtomicBlock] = []
        current_sents: list[str] = []

        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue
            if self.count_tokens(sent) > limit:
                if current_sents:
                    joined = " ".join(current_sents)
                    pieces.append(
                        _AtomicBlock(
                            section=section,
                            page_number=page_number,
                            text=joined,
                            token_count=self.count_tokens(joined),
                        )
                    )
                    current_sents = []

                token_ids = self._encode(sent)
                stride = max(limit - self.overlap_tokens, 64)
                for start in range(0, len(token_ids), stride):
                    window_ids = token_ids[start : start + limit]
                    window_text = self._trim_to_max_tokens(self._decode(window_ids), limit)
                    if window_text:
                        pieces.append(
                            _AtomicBlock(
                                section=section,
                                page_number=page_number,
                                text=window_text,
                                token_count=self.count_tokens(window_text),
                            )
                        )
                    if start + limit >= len(token_ids):
                        break
                continue

            candidate = " ".join([*current_sents, sent])
            if current_sents and self.count_tokens(candidate) > limit:
                joined = " ".join(current_sents)
                pieces.append(
                    _AtomicBlock(
                        section=section,
                        page_number=page_number,
                        text=joined,
                        token_count=self.count_tokens(joined),
                    )
                )
                current_sents = [sent]
            else:
                current_sents.append(sent)

        if current_sents:
            joined = " ".join(current_sents)
            pieces.append(
                _AtomicBlock(
                    section=section,
                    page_number=page_number,
                    text=joined,
                    token_count=self.count_tokens(joined),
                )
            )
        return pieces

    def _extract_section_groups(self, parsed_doc: ParsedDocument) -> list[tuple[str, list[_AtomicBlock]]]:
        """Walk pages in order, carrying section state smoothly across page breaks."""
        current_section = "Title / Front Matter"
        section_groups: list[tuple[str, list[_AtomicBlock]]] = []

        def append_block(block: _AtomicBlock) -> None:
            if not section_groups or section_groups[-1][0] != block.section:
                section_groups.append((block.section, [block]))
            else:
                section_groups[-1][1].append(block)

        for page in parsed_doc.pages:
            if not page.markdown:
                continue
            raw_blocks = self._split_page_into_markdown_blocks(page.markdown)
            for raw in raw_blocks:
                heading_match = _HEADING_RE.match(raw)
                if heading_match:
                    heading_title = " ".join(heading_match.group(2).split())
                    if heading_title:
                        current_section = heading_title
                    append_block(
                        _AtomicBlock(
                            section=current_section,
                            page_number=page.page_number,
                            text=raw,
                            token_count=self.count_tokens(raw),
                            is_heading=True,
                        )
                    )
                    continue

                # Leave ~40-token headroom so section headings + overlap fit alongside split blocks.
                block_limit = max(self.max_tokens - 40, 120)
                for sub_block in self._split_oversized_block(
                    current_section,
                    page.page_number,
                    raw,
                    max_block_tokens=block_limit,
                ):
                    append_block(sub_block)

        return section_groups

    def _chunk_section(
        self,
        section: str,
        blocks: list[_AtomicBlock],
        paper: PaperMetadata,
        start_chunk_index: int,
    ) -> list[DocumentChunk]:
        """Pack one section's blocks into 300-400 token chunks with ~50 token overlap."""
        # Skip degenerate sections containing only a bare heading and zero body content.
        if all(block.is_heading for block in blocks):
            return []

        chunks: list[DocumentChunk] = []
        idx = 0
        overlap_prefix = ""
        chunk_idx = start_chunk_index

        while idx < len(blocks):
            selected_blocks: list[_AtomicBlock] = []
            candidate_parts: list[str] = [overlap_prefix] if overlap_prefix else []

            while idx < len(blocks):
                nxt = blocks[idx]
                trial_text = "\n\n".join([*candidate_parts, nxt.text]).strip()
                trial_tokens = self.count_tokens(trial_text)

                if trial_tokens > self.max_tokens:
                    if not selected_blocks and overlap_prefix:
                        # Drop overlap on this step if overlap + single block exceeds max_tokens.
                        candidate_parts = []
                        trial_text = nxt.text
                        trial_tokens = self.count_tokens(trial_text)
                        if trial_tokens <= self.max_tokens:
                            selected_blocks.append(nxt)
                            candidate_parts.append(nxt.text)
                            idx += 1
                            continue
                    break

                selected_blocks.append(nxt)
                candidate_parts.append(nxt.text)
                idx += 1

                # Look ahead: if we have reached target_tokens (350) and plenty of content remains
                # to form a full >= min_tokens (300) follow-up chunk, cut here so both stay in 300-400.
                if trial_tokens >= self.target_tokens and idx < len(blocks):
                    remaining_text = "\n\n".join(b.text for b in blocks[idx:])
                    if self.count_tokens(remaining_text) + self.overlap_tokens >= self.min_tokens:
                        break

            if not selected_blocks:
                # Defensive guard: force-trim single oversized block rather than stalling.
                forced = blocks[idx]
                idx += 1
                chunk_text = self._trim_to_max_tokens(forced.text, self.max_tokens)
                pages_spanned = [forced.page_number]
                primary_page = forced.page_number
            elif all(b.is_heading for b in selected_blocks) and idx < len(blocks):
                # Never emit an orphan heading-only chunk; merge heading with the next body block.
                nxt = blocks[idx]
                idx += 1
                merged_blocks = [*selected_blocks, nxt]
                raw_chunk_text = "\n\n".join(b.text for b in merged_blocks).strip()
                chunk_text = self._trim_to_max_tokens(raw_chunk_text, self.max_tokens)
                pages_spanned = sorted({b.page_number for b in merged_blocks})
                primary_page = merged_blocks[0].page_number
                selected_blocks = merged_blocks
            else:
                raw_chunk_text = "\n\n".join(candidate_parts).strip()
                chunk_text = self._trim_to_max_tokens(raw_chunk_text, self.max_tokens)
                pages_spanned = sorted({b.page_number for b in selected_blocks})
                primary_page = selected_blocks[0].page_number

            token_count = self.count_tokens(chunk_text)
            is_trailing = idx >= len(blocks)

            # Merge tiny trailing chunks (<40 tokens) into the previous chunk in the same
            # section if their combined non-overlapping text stays within max_tokens (400).
            if (
                is_trailing
                and chunks
                and token_count < self.merge_trailing_threshold
            ):
                prev_chunk = chunks[-1]
                new_body = (
                    "\n\n".join(b.text for b in selected_blocks).strip()
                    if selected_blocks
                    else chunk_text
                )
                merged_text = f"{prev_chunk.text}\n\n{new_body}".strip()
                merged_tokens = self.count_tokens(merged_text)
                if merged_tokens <= self.max_tokens:
                    prev_chunk.text = merged_text
                    prev_chunk.token_count = merged_tokens
                    prev_chunk.page_numbers = sorted(
                        set(prev_chunk.page_numbers) | set(pages_spanned)
                    )
                    overlap_prefix = ""
                    continue

            chunk_id = f"{paper.paper_id}::p{primary_page}::c{chunk_idx:04d}"
            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    paper_id=paper.paper_id,
                    title=paper.title,
                    section=section,
                    page_number=primary_page,
                    page_numbers=pages_spanned,
                    arxiv_url=paper.arxiv_url,
                    text=chunk_text,
                    token_count=token_count,
                    chunk_index=chunk_idx,
                )
            )
            chunk_idx += 1

            if idx < len(blocks):
                non_overlap_text = "\n\n".join(b.text for b in selected_blocks).strip()
                max_allowed_overlap = min(
                    self.overlap_tokens,
                    max(0, self.max_tokens - blocks[idx].token_count - 4),
                )
                overlap_prefix = self._tail_overlap_text(non_overlap_text, max_allowed_overlap)
            else:
                overlap_prefix = ""

        return chunks

    def chunk_document(self, parsed_doc: ParsedDocument, paper: PaperMetadata) -> list[DocumentChunk]:
        """Chunk an entire parsed document into token-bounded, section-aware `DocumentChunk`s."""
        section_groups = self._extract_section_groups(parsed_doc)
        all_chunks: list[DocumentChunk] = []

        for section, blocks in section_groups:
            section_chunks = self._chunk_section(
                section=section,
                blocks=blocks,
                paper=paper,
                start_chunk_index=len(all_chunks),
            )
            all_chunks.extend(section_chunks)

        return all_chunks

