"""Cosine similarity written directly for learning and small document sets."""
import math
from dataclasses import dataclass

from .chunking import Chunk


def validate_vector(vector):
    if (not isinstance(vector, list) or not vector or
            any(isinstance(x, bool) or not isinstance(x, (int, float)) or
                not math.isfinite(x) for x in vector)):
        raise ValueError("Vectors must be nonempty lists of finite numbers")
    norm = math.hypot(*vector)
    if not math.isfinite(norm) or norm == 0:
        raise ValueError("Vectors must have a finite, nonzero norm")
    return norm


def cosine_similarity(a, b):
    norm_a, norm_b = validate_vector(a), validate_vector(b)
    if len(a) != len(b):
        raise ValueError("Embedding dimensions do not match")
    return max(-1.0, min(1.0, sum((x / norm_a) * (y / norm_b)
                                for x, y in zip(a, b))))


@dataclass(frozen=True)
class SearchHit:
    chunk: Chunk
    score: float


def search(index, question, provider, top_k=5, min_score=None, strategy="semantic"):
    if strategy not in ("semantic", "hybrid"):
        raise ValueError("Choose semantic or hybrid retrieval")
    index.validate()
    if not question.strip():
        raise ValueError("Question cannot be empty")
    if top_k < 1:
        raise ValueError("top_k must be positive")
    if min_score is not None and (not math.isfinite(min_score) or not -1 <= min_score <= 1):
        raise ValueError("min_score must be between -1 and 1")
    if getattr(provider, "provider_name", "openai") != index.provider:
        raise ValueError("Query and index providers must match; rebuild the index")
    if provider.embedding_model != index.embedding_model:
        raise ValueError("Query and index embedding models must match; rebuild the index")
    if not index.chunks:
        return []
    vectors = provider.embed([question])
    if len(vectors) != 1:
        raise ValueError("Expected one query embedding")
    hits = [SearchHit(chunk, cosine_similarity(vectors[0], vector))
            for chunk, vector in zip(index.chunks, index.vectors)]
    hits.sort(key=lambda hit: hit.score, reverse=True)
    hits = [hit for hit in hits if min_score is None or hit.score >= min_score]
    if strategy == "hybrid":
        from .lexical import hybrid_order
        hits = hybrid_order(hits, question)
    return hits[:top_k]
