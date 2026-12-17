"""Real local-model smoke test; run after starting Ollama and pulling models.

Use --wait to finish setup automatically while the model downloads are running.
Results contain lecture excerpts and remain under ignored data/.
"""
import argparse
import json
from pathlib import Path
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from collegedimag.index import build_index
from collegedimag.providers import OllamaProvider
from collegedimag.rag import answer_question
from collegedimag.retrieval import search


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--pdf", type=Path, default=ROOT / "data/sample_pdfs/iml_Week 9_SVM_Lecture_1.pdf")
    parser.add_argument("--question", default="What is the maximum margin principle?")
    args = parser.parse_args()
    deadline = time.monotonic() + 3 * 60 * 60

    def require_model(name):
        while True:
            try:
                with urlopen("http://127.0.0.1:11434/api/tags", timeout=5) as response:
                    names = {item["name"] for item in json.load(response)["models"]}
                if name in names:
                    return
            except (URLError, TimeoutError):
                pass
            if not args.wait or time.monotonic() >= deadline:
                raise RuntimeError(f"Local model {name} is not ready. Start Ollama and finish its download.")
            time.sleep(10)

    provider = OllamaProvider()
    print("Waiting for local embedding model...", flush=True)
    require_model("embeddinggemma:latest")
    print("Building local PDF index...", flush=True)
    index = build_index([args.pdf], provider)
    index.save(ROOT / "data/index.json")
    question = args.question
    hits = search(index, question, provider, top_k=3)
    results = {"provider": "ollama", "embedding_model": provider.embedding_model,
               "chat_model": provider.chat_model, "chunks": len(index.chunks),
               "retrieval": [{**hit.chunk.to_dict(), "score": hit.score} for hit in hits]}
    print(f"Index saved: {len(index.chunks)} chunks; retrieved pages {[h.chunk.page_number for h in hits]}", flush=True)
    print("Waiting for local answer model...", flush=True)
    require_model("gemma3:4b")
    results["supported_question"] = vars(answer_question(index, question, provider, top_k=3))
    print(results["supported_question"]["text"], flush=True)
    results["unrelated_question"] = vars(answer_question(
        index, "How should I grow tomatoes indoors?", provider, top_k=3))
    path = ROOT / "data/local-validation.json"
    path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    if results["supported_question"]["insufficient_context"] or not results["supported_question"]["sources"]:
        raise RuntimeError("The supported question was not answered with citations; inspect data/local-validation.json")
    if not results["unrelated_question"]["insufficient_context"]:
        raise RuntimeError("The unrelated question was not declined; inspect data/local-validation.json")
    print(f"Real local-model results saved: {path}", flush=True)


if __name__ == "__main__":
    main()
