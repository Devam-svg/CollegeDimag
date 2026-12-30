"""Small BM25 keyword scorer; complements semantic retrieval for exact terms."""
from collections import Counter
import math
import re
import unicodedata

STOP_WORDS = set('a an the is are was were be been being of to in on at for from by and or as with '
                 'what which who how when where why do does did this that these those it its '
                 'can could would should may might will have has had we you they their our'.split())


def tokens(text):
    normalized = unicodedata.normalize('NFKC', text).casefold()
    return [word for word in re.findall(r'[^\W_]+', normalized) if word not in STOP_WORDS]


def bm25_scores(texts, question):
    documents = [Counter(tokens(text)) for text in texts]
    if not documents:
        return []
    lengths = [sum(doc.values()) for doc in documents]
    average = sum(lengths) / len(lengths) or 1
    query = set(tokens(question))
    counts = {word: sum(word in doc for doc in documents) for word in query}
    scores = []
    for doc, length in zip(documents, lengths):
        score = 0.0
        for word in query:
            frequency = doc[word]
            if frequency:
                idf = math.log(1 + (len(documents)-counts[word]+0.5)/(counts[word]+0.5))
                score += idf * frequency * 2.5 / (frequency + 1.5 * (0.25 + 0.75*length/average))
        scores.append(score)
    return scores


def hybrid_order(hits, question, lexical_weight=0.5):
    """Weighted reciprocal-rank fusion; raw cosine scores retain their meaning."""
    scores = bm25_scores([hit.chunk.text for hit in hits], question)
    if not any(scores):
        return hits
    keyword = sorted(range(len(hits)), key=lambda i: (-scores[i], i))
    lexical_ranks = {i: rank for rank, i in enumerate(keyword, 1) if scores[i] > 0}
    fused = [(i, (1-lexical_weight)/(60+i+1) +
                  (lexical_weight/(60+lexical_ranks[i]) if i in lexical_ranks else 0))
             for i in range(len(hits))]
    return [hits[i] for i, _ in sorted(fused, key=lambda item: (-item[1], item[0]))]
