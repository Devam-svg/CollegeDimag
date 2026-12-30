"""Run with .venv/bin/python -m collegedimag --help."""
import argparse
import json
import sys

from .index import DocumentIndex, build_index, prepare_chunks
from .providers import OpenAIProvider, OllamaProvider, ProviderError
from .rag import answer_question
from .retrieval import search


def main(argv=None):
    parser = argparse.ArgumentParser(description="CollegeDimag — PDF question answering with citations")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("inspect", "index"):
        command = sub.add_parser(name)
        command.add_argument("pdfs", nargs="+")
        command.add_argument("--chunk-size", type=int, default=1200)
        command.add_argument("--overlap", type=int, default=150)
        if name == "index":
            command.add_argument("--output", default="data/index.json")
            command.add_argument("--provider", choices=["ollama", "openai"], default="ollama")
            command.add_argument("--embedding-model")
    for name in ("search", "ask"):
        command = sub.add_parser(name)
        command.add_argument("question")
        command.add_argument("--index", default="data/index.json")
        command.add_argument("--top-k", type=int, default=5)
        command.add_argument("--min-score", type=float)
        command.add_argument("--retrieval", choices=["semantic", "hybrid"], default="hybrid")
        command.add_argument("--json", action="store_true")
        command.add_argument("--provider", choices=["ollama", "openai"], help="Must match the saved index")
        if name == "ask":
            command.add_argument("--model", help="Overrides the provider's answer model")
    args = parser.parse_args(argv)
    try:
        if args.command == "inspect":
            chunks = prepare_chunks(args.pdfs, args.chunk_size, args.overlap)
            print(f"{len(chunks)} chunks from {len(args.pdfs)} PDF(s). No API calls made.")
            for chunk in chunks[:3]:
                print(f"\n{chunk.source}, page {chunk.page_number}, chars {chunk.start_char}:{chunk.end_char}")
                print(chunk.text[:300])
        elif args.command == "index":
            provider_class = OllamaProvider if args.provider == "ollama" else OpenAIProvider
            default_model = "embeddinggemma" if args.provider == "ollama" else "text-embedding-3-small"
            provider = provider_class(embedding_model=args.embedding_model or default_model)
            index = build_index(args.pdfs, provider, args.chunk_size, args.overlap)
            index.save(args.output)
            print(f"Saved {len(index.chunks)} chunks and embeddings to {args.output}")
        else:
            index = DocumentIndex.load(args.index)
            if args.provider is not None and args.provider != index.provider:
                raise ValueError("Provider differs from saved index; rebuild with your chosen provider")
            provider_class = OllamaProvider if index.provider == "ollama" else OpenAIProvider
            provider = provider_class(embedding_model=index.embedding_model,
                                      chat_model=getattr(args, "model", None))
            if args.command == "search":
                hits = search(index, args.question, provider, args.top_k, args.min_score, strategy=args.retrieval)
                result = [{**hit.chunk.to_dict(), "score": hit.score} for hit in hits]
                if args.json:
                    print(json.dumps(result, ensure_ascii=False, indent=2))
                else:
                    if not hits:
                        print("No matching chunks.")
                    for hit in hits:
                        print(f"\n{hit.chunk.source}, page {hit.chunk.page_number} | cosine {hit.score:.3f}")
                        print(hit.chunk.text)
            else:
                answer = answer_question(index, args.question, provider, args.top_k, args.min_score, strategy=args.retrieval)
                if args.json:
                    print(json.dumps(vars(answer), ensure_ascii=False, indent=2))
                else:
                    print(answer.text)
                    if answer.sources:
                        print("\nSources:")
                        for source in answer.sources:
                            print(f"[{source['id']}] {source['source']}, page {source['page_number']}")
        return 0
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
