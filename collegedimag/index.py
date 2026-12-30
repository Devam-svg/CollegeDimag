"""Persist embeddings with the exact text and metadata used to create them."""
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .chunking import Chunk, chunk_pages
from .pdf_extractor import extract_pdf_pages
from .retrieval import validate_vector


@dataclass
class DocumentIndex:
    embedding_model: str
    chunks: list[Chunk]
    vectors: list[list[float]]
    provider: str = "openai"

    def __post_init__(self):
        self.validate()

    def validate(self):
        if self.provider not in ("openai", "ollama"):
            raise ValueError("Unsupported index provider")
        if not isinstance(self.embedding_model, str) or not self.embedding_model.strip():
            raise ValueError("Index must specify an embedding model")
        if not isinstance(self.chunks, list) or not isinstance(self.vectors, list):
            raise ValueError("Chunks and vectors must be lists")
        if len(self.chunks) != len(self.vectors):
            raise ValueError("Chunk/vector counts do not match")
        for chunk in self.chunks:
            if (not isinstance(chunk, Chunk) or
                    any(not isinstance(value, str) or not value.strip()
                        for value in (chunk.chunk_id, chunk.source, chunk.text)) or
                    any(type(value) is not int for value in
                        (chunk.page_number, chunk.start_char, chunk.end_char))):
                raise ValueError("Invalid chunk metadata types")
        ids = [chunk.chunk_id for chunk in self.chunks]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate chunk IDs in index")
        dimensions = set()
        for chunk, vector in zip(self.chunks, self.vectors):
            if (not chunk.chunk_id or not chunk.source or chunk.page_number < 1 or
                    not chunk.text.strip() or chunk.start_char < 0 or
                    chunk.end_char - chunk.start_char != len(chunk.text)):
                raise ValueError("Invalid chunk metadata")
            if chunk.document_id is not None and (not isinstance(chunk.document_id, str) or
                    not chunk.document_id.strip()):
                raise ValueError("Invalid document identity")
            validate_vector(vector)
            dimensions.add(len(vector))
        if len(dimensions) > 1:
            raise ValueError("Inconsistent embedding dimensions")

    def save(self, path):
        self.validate()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": 3, "provider": self.provider, "embedding_model": self.embedding_model,
                   "chunks": [chunk.to_dict() for chunk in self.chunks],
                   "vectors": self.vectors}
        # Write then replace, so a failed save cannot destroy a working index.
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                             delete=False) as handle:
                temporary = Path(handle.name)
                json.dump(payload, handle, ensure_ascii=False, allow_nan=False)
            os.replace(temporary, path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, path):
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            if data["version"] not in (1, 2, 3):
                raise ValueError("Unsupported index version")
            return cls(data["embedding_model"], [Chunk(**item) for item in data["chunks"]],
                       data["vectors"], "openai" if data["version"] == 1 else data["provider"])
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise ValueError(f"Invalid index file: {path}; rebuild it") from exc


def prepare_chunks(pdf_paths, chunk_size=1200, overlap=150):
    if not pdf_paths:
        raise ValueError("Provide at least one PDF")
    paths = [Path(path) for path in pdf_paths]
    if len({path.name for path in paths}) != len(paths):
        raise ValueError("PDF filenames must be unique for unambiguous citations")
    pages = [page for path in paths for page in extract_pdf_pages(path)]
    chunks = chunk_pages(pages, chunk_size, overlap)
    if not chunks:
        raise ValueError("No extractable text found; scanned PDFs may require OCR")
    return chunks


def build_index(pdf_paths, provider, chunk_size=1200, overlap=150):
    chunks = prepare_chunks(pdf_paths, chunk_size, overlap)
    vectors = provider.embed([chunk.text for chunk in chunks])
    return DocumentIndex(provider.embedding_model, chunks, vectors,
                         getattr(provider, "provider_name", "openai"))
