"""Tie source-comparison ratings to the exact answer that was reviewed."""
from hashlib import sha256
import json


def answer_fingerprint(answer):
    payload = {'text':answer['text'], 'insufficient_context':answer['insufficient_context'],
               'citations':[{key:source[key] for key in ('id','page_number','chunk_id')}
                            for source in answer['sources']]}
    return sha256(json.dumps(payload,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


def verified_review(row, reviews):
    review = reviews[row['strategy'] + ':' + row['id']]
    if 'answer' not in row or answer_fingerprint(row['answer']) != review['answer_sha256']:
        raise ValueError('The answer changed; review this run before reporting correctness ratings.')
    return {'rating':review['rating'],'note':review['note']}
