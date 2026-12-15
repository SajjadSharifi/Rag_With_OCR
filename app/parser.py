import logging
from dataclasses import dataclass
from pathlib import Path

import fitz  # PyMuPDF
from docx import Document as DocxDocument

from app.config import settings
from app.normalizer import clean_display_text, is_garbled_text

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".pptx", ".txt", ".md"}


@dataclass
class ParsedPage:
    page_number: int
    text: str


class DocumentParser:
    """
    Extracts structured text (preferably Markdown) from Persian organizational files.
    Uses Docling by default for PDF/DOCX/PPTX to preserve tables and headings,
    with a lightweight PyMuPDF/python-docx fallback.
    """

    def __init__(self, use_docling: bool | None = None) -> None:
        self.use_docling = settings.use_docling if use_docling is None else use_docling
        self._docling_converter = None

    def _get_docling_converter(self):
        if self._docling_converter is None:
            from docling.document_converter import DocumentConverter
            logger.info("Initializing Docling DocumentConverter...")
            self._docling_converter = DocumentConverter()
        return self._docling_converter

    def parse(self, file_path: Path) -> list[ParsedPage]:
        ext = file_path.suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file extension: {ext}")

        if ext in {".txt", ".md"}:
            raw_text = file_path.read_text(encoding="utf-8", errors="replace")
            cleaned = clean_display_text(raw_text)
            return [ParsedPage(page_number=1, text=cleaned)] if cleaned else []

        if self.use_docling:
            try:
                pages = self._parse_with_docling(file_path)
                if pages:
                    return pages
                logger.warning("Docling returned empty content for %s; trying fallback.", file_path.name)
            except Exception as exc:
                logger.warning("Docling failed on %s (%s); trying fallback.", file_path.name, exc)

        if ext == ".pdf":
            return self._parse_pdf_fallback(file_path)
        if ext == ".docx":
            return self._parse_docx_fallback(file_path)

        raise RuntimeError(f"Unable to parse {file_path.name} without Docling.")

    def _parse_with_docling(self, file_path: Path) -> list[ParsedPage]:
        converter = self._get_docling_converter()
        result = converter.convert(str(file_path))
        doc = result.document

        pages: list[ParsedPage] = []
        # Attempt page-by-page Markdown export to preserve exact page citations
        page_numbers = sorted(doc.pages.keys()) if hasattr(doc, "pages") and doc.pages else []

        if page_numbers:
            for page_no in page_numbers:
                try:
                    page_md = doc.export_to_markdown(page_no=page_no)
                except TypeError:
                    # Older Docling versions do not accept page_no; fall back to full export
                    pages = []
                    break

                cleaned = clean_display_text(page_md)
                if cleaned:
                    if is_garbled_text(cleaned):
                        logger.warning(
                            "Low text quality detected on %s page %d (possible broken font/scan).",
                            file_path.name,
                            page_no,
                        )
                    pages.append(ParsedPage(page_number=int(page_no), text=cleaned))

            if pages:
                return pages

        # Fallback: single full-document Markdown export
        full_md = clean_display_text(doc.export_to_markdown())
        return [ParsedPage(page_number=1, text=full_md)] if full_md else []

    def _parse_pdf_fallback(self, file_path: Path) -> list[ParsedPage]:
        pages: list[ParsedPage] = []
        with fitz.open(str(file_path)) as pdf:
            for idx, page in enumerate(pdf, start=1):
                cleaned = clean_display_text(page.get_text("text"))
                if not cleaned or is_garbled_text(cleaned):
                    logger.warning(
                        "Page %d of %s appears scanned or has broken Persian CMap; OCR required.",
                        idx,
                        file_path.name,
                    )
                if cleaned:
                    pages.append(ParsedPage(page_number=idx, text=cleaned))
        return pages

    def _parse_docx_fallback(self, file_path: Path) -> list[ParsedPage]:
        doc = DocxDocument(str(file_path))
        blocks: list[str] = []

        for para in doc.paragraphs:
            text = para.text.strip()
            if not text:
                continue
            # Convert Word heading styles to Markdown headings for structure-aware chunking
            style_name = (para.style.name or "").lower() if para.style else ""
            if "heading 1" in style_name:
                blocks.append(f"# {text}")
            elif "heading 2" in style_name:
                blocks.append(f"## {text}")
            elif "heading" in style_name:
                blocks.append(f"### {text}")
            else:
                blocks.append(text)

        # Append tables in Markdown format so column-value alignment is preserved
        for table in doc.tables:
            rows_md = []
            for r_idx, row in enumerate(table.rows):
                cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
                rows_md.append("| " + " | ".join(cells) + " |")
                if r_idx == 0:
                    rows_md.append("| " + " | ".join(["---"] * len(cells)) + " |")
            if rows_md:
                blocks.append("\n".join(rows_md))

        full_text = clean_display_text("\n\n".join(blocks))
        return [ParsedPage(page_number=1, text=full_text)] if full_text else []