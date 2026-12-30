"""Split pages into overlapping windows without losing citation metadata."""
from dataclasses import asdict, dataclass
from hashlib import sha256

from .pdf_extractor import PageRecord


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    source: str
    page_number: int
    start_char: int
    end_char: int
    text: str
    document_id: str | None = None

    def to_dict(self):
        return asdict(self)


def chunk_pages(pages: list[PageRecord], chunk_size: int = 1200,
                overlap: int = 150) -> list[Chunk]:
    """Character windows; offsets refer to the original extracted page text.

    Prefer a whitespace boundary in the final quarter of each window. Never
    join pages: a chunk must have exactly one unambiguous page citation.
    """
    if not 1 <= chunk_size <= 2000 or not 0 <= overlap < chunk_size:
        raise ValueError("Use chunk_size 1–2000 and 0 <= overlap < chunk_size")
    chunks = []
    for page in pages:
        text = page["text"]
        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            if end < len(text):
                boundaries = [i for i in range(start + chunk_size * 3 // 4, end)
                              if text[i].isspace() and i + 1 - start > overlap]
                if boundaries:
                    end = boundaries[-1] + 1
            if text[start:end].strip():
                identity = f"{page['source']}\0{page['page_number']}\0{start}\0{text[start:end]}"
                if page.get("document_id"):
                    identity = page["document_id"] + "\0" + identity
                chunks.append(Chunk(sha256(identity.encode()).hexdigest()[:24],
                                    page["source"], page["page_number"],
                                    start, end, text[start:end], page.get("document_id")))
            if end == len(text):
                break
            start = max(start + 1, end - overlap)
    return chunks
