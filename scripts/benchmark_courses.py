"""Compare retrieval strategies and chunk sizes across three labeled corpora."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from collegedimag.chunking import chunk_pages
from collegedimag.index import DocumentIndex
from collegedimag.lexical import bm25_scores
from collegedimag.pdf_extractor import extract_pdf_pages
from collegedimag.providers import OllamaProvider
from collegedimag.rag import answer_question
from collegedimag.retrieval import search


def corpora():
    fixture = json.loads(Path("evaluation/svm_questions.json").read_text())
    yield ("Machine Learning", "lecture",
           extract_pdf_pages(Path("data/sample_pdfs") / fixture["source"]), fixture["cases"])
    for fixture in json.loads(Path("evaluation/extra_courses.json").read_text()):
        subject = fixture["subject"]
        pages, cases = [], []
        for i, page in enumerate(fixture["pages"], 1):
            pages.append({"source": subject + " benchmark notes", "page_number": i, "text": page["text"]})
            for question, expected in page["questions"]:
                cases.append({"question": question, "expected_answer": expected, "expected_pages": [i]})
        yield subject, "authored benchmark notes", pages, cases


class PrecomputedQueries:
    def __init__(self, provider, vectors):
        self.provider = provider
        self.embedding_model = provider.embedding_model
        self.provider_name = provider.provider_name
        self.vectors = vectors

    def embed(self, texts):
        return [self.vectors[text] for text in texts]

    def generate(self, *args):
        return self.provider.generate(*args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--answer-sample", action="store_true", help="Generate paired answers for one question per subject and chunk size.")
    parser.add_argument("--output", type=Path, default=Path("data/course-benchmark.json"))
    args = parser.parse_args()
    real = OllamaProvider()
    report = {"embedding_model": real.embedding_model, "chat_model": real.chat_model, "corpora": [],
              "retrieval": [], "answer_samples": []}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for subject, kind, pages, cases in corpora():
        report["corpora"].append({"subject": subject, "kind": kind, "cases": len(cases)})
        questions = [case["question"] for case in cases]
        provider = PrecomputedQueries(real, dict(zip(questions, real.embed(questions))))
        for size in (240, 600, 1200):
            chunks = chunk_pages(pages, size, size // 8)
            index = DocumentIndex(real.embedding_model, chunks, real.embed([chunk.text for chunk in chunks]), real.provider_name)
            for strategy in ("keyword", "semantic", "hybrid"):
                measurements = []
                for case in cases:
                    gold = set(case["expected_pages"])
                    if not gold:
                        continue
                    start = time.perf_counter()
                    if strategy == "keyword":
                        scores = bm25_scores([chunk.text for chunk in chunks], case["question"])
                        order = sorted(range(len(chunks)), key=lambda i: -scores[i])
                        ranked = [chunks[i].page_number for i in order if scores[i] > 0][:5]
                    else:
                        hits = search(index, case["question"], provider, top_k=5, strategy=strategy)
                        ranked = [hit.chunk.page_number for hit in hits]
                    elapsed = (time.perf_counter() - start) * 1000
                    measurements.append({"question": case["question"], "pages": ranked,
                                         "recall_at_5": len(gold.intersection(ranked)) / len(gold),
                                         "mrr_at_5": next((1 / i for i, page in enumerate(ranked, 1) if page in gold), 0),
                                         "ranking_ms": elapsed})
                report["retrieval"].append({"subject": subject, "chunk_chars": size, "strategy": strategy,
                    "chunks": len(chunks), "recall_at_5": statistics.mean(m["recall_at_5"] for m in measurements),
                    "mrr_at_5": statistics.mean(m["mrr_at_5"] for m in measurements),
                    "median_ranking_ms": statistics.median(m["ranking_ms"] for m in measurements), "cases": measurements})
            if args.answer_sample:
                case = next(case for case in cases if case["expected_pages"])
                start = time.perf_counter()
                try:
                    answer = asdict(answer_question(index, case["question"], provider, top_k=3, strategy="hybrid"))
                    answer["sources"] = [{k: s[k] for k in ("id", "page_number")} for s in answer["sources"]]
                except Exception as exc:
                    answer = {"error": str(exc)}
                report["answer_samples"].append({"subject": subject, "chunk_chars": size,
                    "question": case["question"], "reference": case.get("expected_answer"),
                    "seconds": time.perf_counter() - start, "answer": answer})
            temporary = args.output.with_suffix(".tmp")
            temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2))
            temporary.replace(args.output)
            print(subject, size, flush=True)


if __name__ == "__main__":
    main()
