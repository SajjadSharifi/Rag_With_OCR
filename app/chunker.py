import re
from dataclasses import dataclass

from app.config import settings
from app.normalizer import normalize_for_search
from app.parser import ParsedPage

_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+)$")


@dataclass
class TextChunk:
    chunk_index: int
    page_number: int
    section_title: str
    display_text: str
    search_text: str


class StructureAwareChunker:
    """
    Splits Markdown pages by headings and logical paragraphs while avoiding
    blind splits across Markdown tables.
    """

    def __init__(
        self,
        chunk_size: int = settings.chunk_size,
        chunk_overlap: int = settings.chunk_overlap,
    ) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_pages(self, pages: list[ParsedPage]) -> list[TextChunk]:
        chunks: list[TextChunk] = []
        current_section = "مقدمه / عمومی"
        chunk_index = 0

        for page in pages:
            sections = self._split_into_sections(page.text, current_section)
            for section_title, section_body in sections:
                current_section = section_title
                blocks = self._split_blocks_preserving_tables(section_body)
                merged_texts = self._merge_blocks(blocks)

                for text in merged_texts:
                    # Include section title in search text to preserve semantic context
                    search_input = f"{section_title}\n{text}" if section_title else text
                    chunks.append(
                        TextChunk(
                            chunk_index=chunk_index,
                            page_number=page.page_number,
                            section_title=section_title,
                            display_text=text,
                            search_text=normalize_for_search(search_input),
                        )
                    )
                    chunk_index += 1

        return chunks

    def _split_into_sections(
        self, text: str, initial_section: str
    ) -> list[tuple[str, str]]:
        sections: list[tuple[str, str]] = []
        current_title = initial_section
        buffer: list[str] = []

        for line in text.splitlines():
            match = _HEADING_RE.match(line.strip())
            if match:
                if buffer:
                    body = "\n".join(buffer).strip()
                    if body:
                        sections.append((current_title, body))
                    buffer = []
                current_title = match.group(2).strip()
            else:
                buffer.append(line)

        if buffer:
            body = "\n".join(buffer).strip()
            if body:
                sections.append((current_title, body))

        return sections

    def _split_blocks_preserving_tables(self, text: str) -> list[str]:
        """Groups consecutive Markdown table lines into a single atomic block."""
        blocks: list[str] = []
        current_lines: list[str] = []
        in_table = False

        for line in text.splitlines():
            stripped = line.strip()
            is_table_line = stripped.startswith("|") and stripped.endswith("|")

            if is_table_line:
                if not in_table and current_lines:
                    blocks.append("\n".join(current_lines).strip())
                    current_lines = []
                in_table = True
                current_lines.append(line)
            else:
                if in_table:
                    blocks.append("\n".join(current_lines).strip())
                    current_lines = []
                    in_table = False

                if stripped == "":
                    if current_lines:
                        blocks.append("\n".join(current_lines).strip())
                        current_lines = []
                else:
                    current_lines.append(line)

        if current_lines:
            blocks.append("\n".join(current_lines).strip())

        return [b for b in blocks if b]

    def _merge_blocks(self, blocks: list[str]) -> list[str]:
        results: list[str] = []
        current = ""

        for block in blocks:
            # Handle oversized single blocks (e.g., long unbroken paragraphs)
            if len(block) > self.chunk_size and not block.startswith("|"):
                if current:
                    results.append(current.strip())
                    current = ""
                results.extend(self._split_long_paragraph(block))
                continue

            candidate = f"{current}\n\n{block}".strip() if current else block
            if len(candidate) <= self.chunk_size:
                current = candidate
            else:
                if current:
                    results.append(current.strip())
                # Carry overlap tail unless the previous or new block is a Markdown table
                overlap = ""
                if current and not current.startswith("|") and not block.startswith("|"):
                    overlap = current[-self.chunk_overlap :].strip()
                current = f"{overlap}\n{block}".strip() if overlap else block

        if current:
            results.append(current.strip())

        return results

    def _split_long_paragraph(self, paragraph: str) -> list[str]:
        pieces: list[str] = []
        start = 0
        length = len(paragraph)
        step = max(1, self.chunk_size - self.chunk_overlap)

        while start < length:
            end = min(length, start + self.chunk_size)
            # Try to break on a space to avoid cutting Persian words in half
            if end < length:
                space_idx = paragraph.rfind(" ", start, end)
                if space_idx > start + int(self.chunk_size * 0.5):
                    end = space_idx
            piece = paragraph[start:end].strip()
            if piece:
                pieces.append(piece)
            if end >= length:
                break
            start = max(start + step, end - self.chunk_overlap)

        return pieces