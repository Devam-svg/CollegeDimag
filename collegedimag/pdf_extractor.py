from pathlib import Path
from typing import NotRequired, TypedDict

import pymupdf


class PageRecord(TypedDict):
    source: str
    page_number: int
    text: str
    document_id: NotRequired[str]


def extract_pdf_pages(pdf_path: str | Path) -> list[PageRecord]:
    """Extract one record per page, using 1-based PDF page numbers."""
    path = Path(pdf_path)

    if not path.is_file():
        raise FileNotFoundError(f"PDF file not found: {path}")

    records: list[PageRecord] = []

    with pymupdf.open(path) as document:
        if not document.is_pdf:
            raise ValueError(f"Expected a PDF file: {path}")

        if document.needs_pass:
            raise ValueError(f"Password-protected PDF is unsupported: {path}")

        for page_number, page in enumerate(document, start = 1):
            text = page.get_text("text", sort=True).strip()
            record: PageRecord = {"source": path.name, "page_number": page_number, "text": text}
            records.append(record)

    return records