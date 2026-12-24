from pathlib import Path
from typing import Any

from app.ingestion.models import ChunkType, ParsedBlock, ParsedDocument


def build_converter(*, enable_ocr: bool = False) -> Any:
    """Create a reusable Docling PDF converter (lazy import keeps startup fast)."""
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    pipeline_options = PdfPipelineOptions()
    pipeline_options.do_ocr = enable_ocr
    pipeline_options.do_table_structure = True

    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
        }
    )


def parse_pdf(
    pdf_path: Path,
    *,
    converter: Any | None = None,
    enable_ocr: bool = False,
) -> ParsedDocument:
    """Parse a local PDF into page-anchored prose and Markdown table blocks."""
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")
    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a .pdf file, got: {pdf_path.name}")

    from docling_core.types.doc import (
        ListItem,
        SectionHeaderItem,
        TableItem,
        TextItem,
    )

    active_converter = converter or build_converter(enable_ocr=enable_ocr)
    result = active_converter.convert(pdf_path)
    doc = result.document

    blocks: list[ParsedBlock] = []
    current_section: str | None = None
    last_page = 1

    for item, _level in doc.iterate_items():
        if item.prov:
            page_number = max(int(item.prov[0].page_no), 1)
            last_page = page_number
        else:
            page_number = last_page

        if isinstance(item, SectionHeaderItem):
            heading = item.text.strip()
            if heading:
                current_section = heading
            continue

        if isinstance(item, TableItem):
            markdown = item.export_to_markdown(doc=doc).strip()
            if markdown:
                blocks.append(
                    ParsedBlock(
                        page_number=page_number,
                        chunk_type=ChunkType.TABLE,
                        content=markdown,
                        section=current_section,
                    )
                )
            continue

        if isinstance(item, TextItem | ListItem):
            text = item.text.strip()
            if not text:
                continue
            if isinstance(item, ListItem):
                text = f"- {text}"
            blocks.append(
                ParsedBlock(
                    page_number=page_number,
                    chunk_type=ChunkType.TEXT,
                    content=text,
                    section=current_section,
                )
            )

    page_count = len(doc.pages) or max((b.page_number for b in blocks), default=None)
    return ParsedDocument(page_count=page_count, blocks=blocks)