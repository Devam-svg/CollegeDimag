"""Paired local RAG evaluation. Results are resumable and never alter user chats."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from collegedimag.index import DocumentIndex
from collegedimag.providers import OllamaProvider
from collegedimag.rag import INSTRUCTIONS, answer_question
from collegedimag.retrieval import search

class CachedProvider:
    def __init__(self, real, vectors):
        self.real, self.vectors = real, vectors
        self.provider_name, self.embedding_model = real.provider_name, real.embedding_model
    def embed(self, texts):
        return [self.vectors[text] for text in texts]
    def generate(self, *args):
        return self.real.generate(*args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--answers', action='store_true', help='Generate real answers; slower than retrieval-only.')
    parser.add_argument('--strategies', nargs='+', default=['semantic'])
    parser.add_argument('--output', default='data/evaluation.json')
    args = parser.parse_args()
    fixture = json.loads(Path('evaluation/svm_questions.json').read_text())
    index = DocumentIndex.load('data/index.json')
    real = OllamaProvider(embedding_model=index.embedding_model)
    fingerprint = sha256(json.dumps({'fixture':fixture,'index':[c.to_dict() for c in index.chunks],
                                    'embedding_model':index.embedding_model}, sort_keys=True).encode()).hexdigest()
    cache_path = Path('data/evaluation-vectors.json')
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    if cache.get('fingerprint') != fingerprint:
        texts = [case['question'] for case in fixture['cases']]
        cache = {'fingerprint':fingerprint, 'vectors':dict(zip(texts, real.embed(texts)))}
        cache_path.write_text(json.dumps(cache))
    provider = CachedProvider(real, cache['vectors'])
    output = Path(args.output)
    report = json.loads(output.read_text()) if output.exists() else {'fingerprint':fingerprint,'results':[]}
    if report['fingerprint'] != fingerprint:
        raise ValueError('Evaluation inputs changed. Use another output path.')
    for strategy in args.strategies:
        prompt = Path('evaluation/baseline_prompt.txt').read_text() if strategy == 'semantic' else INSTRUCTIONS
        prompt_hash = sha256(prompt.encode()).hexdigest()
        for case in fixture['cases']:
            prior = next((row for row in report['results'] if row['id']==case['id'] and row['strategy']==strategy), None)
            if prior and args.answers and 'answer' in prior and prior.get('prompt_sha256') != prompt_hash:
                raise ValueError('The generation prompt changed; use a fresh output path for this evaluation.')
            if prior and (not args.answers or 'answer' in prior):
                continue
            start = time.monotonic()
            hits = search(index, case['question'], provider, top_k=3, strategy=strategy)
            pages = [hit.chunk.page_number for hit in hits]
            gold = set(case['expected_pages'])
            row = {**case, 'strategy':strategy,'prompt_sha256':prompt_hash,'chat_model':real.chat_model,'retrieved_pages':pages,
                   'page_recall_at_3':len(gold & set(pages))/len(gold) if gold else None,
                   'reciprocal_rank':next((1/(i+1) for i,p in enumerate(pages) if p in gold),0) if gold else None}
            if args.answers:
                try:
                    answer = answer_question(index, case['question'], provider, top_k=3, strategy=strategy, instructions=prompt)
                    row['answer'] = asdict(answer)
                    row['correct_abstention_decision'] = answer.insufficient_context != case['answerable']
                    cited = {source['page_number'] for source in answer.sources}
                    row['cites_expected_page'] = bool(cited & gold) if gold else None
                    row['citation_ids_valid'] = all(source['chunk_id'] in {c.chunk_id for c in index.chunks}
                                                    for source in answer.sources)
                except Exception as exc:
                    row['answer_error'] = str(exc)
            row['seconds'] = round(time.monotonic()-start,2)
            if prior: report['results'].remove(prior)
            report['results'].append(row)
            output.parent.mkdir(parents=True, exist_ok=True)
            temporary = output.with_suffix('.tmp')
            temporary.write_text(json.dumps(report,indent=2,ensure_ascii=False))
            temporary.replace(output)
            print(strategy,case['id'],pages,row.get('correct_abstention_decision','retrieval only'),flush=True)

if __name__ == '__main__': main()
