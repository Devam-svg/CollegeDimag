"""Export the reviewed local run without copying lecture excerpts into Git."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from collegedimag.evaluation import verified_review
reviews=json.loads(Path('evaluation/reviews.json').read_text())

raw=json.loads(Path('data/evaluation-phase3.json').read_text())
if len(raw['results'])!=60:
    raise ValueError('Expected both complete 30-case runs.')
from collegedimag.rag import INSTRUCTIONS
prompts={'semantic':Path('evaluation/baseline_prompt.txt').read_text(),'hybrid':INSTRUCTIONS}
results=[]
for original in raw['results']:
    row=dict(original)
    row['prompt_sha256']=row.get('prompt_sha256',sha256(prompts[row['strategy']].encode()).hexdigest())
    row.setdefault('chat_model','gemma3:4b')
    row['review']=verified_review(row,reviews)
    if 'answer' in row:
        row['answer']={**row['answer'],'sources':[
            {key:value for key,value in source.items() if key in ('id','source','page_number','chunk_id')}
            for source in row['answer']['sources']]}
    results.append(row)
report={'fixture':'svm_questions.json','review_method':'Codex source-comparison review against supplied lecture; not independent human evaluation.',
        'retrieval_comparison':'Same cached query vectors and unchanged chunks; only ranking differs.',
        'answer_comparison':'Phase 2 semantic retrieval + baseline prompt versus hybrid retrieval + revised prompt.',
        'runtime':'Local Ollama, Gemma 3 4B, EmbeddingGemma. Initial baseline cases used CPU; remaining cases used verified Apple M4 Metal inference.',
        'runtime_metadata':json.loads(Path('evaluation/runtime.json').read_text()),
        'results':results}
Path('evaluation/results.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
lines=['# SVM evaluation results','','30 questions on one 16-page lecture: 24 answerable, 6 unanswerable. Physical PDF pages are 1-based.',
       '', '## Retrieval-only comparison','','Gold-page recall@3 is the fraction of expected pages appearing in the first three results. MRR@3 uses the first expected page. These are page-label metrics, not semantic correctness scores.',
       '', '| Split | Answerable cases | Semantic recall@3 | Hybrid recall@3 | Semantic MRR@3 | Hybrid MRR@3 |',
       '| --- | ---: | ---: | ---: | ---: | ---: |']
for split in ['dev','holdout']:
    subsets={strategy:[r for r in results if r['strategy']==strategy and r['split']==split and r['answerable']] for strategy in ['semantic','hybrid']}
    mean=lambda strategy,key:sum(r[key] for r in subsets[strategy])/len(subsets[strategy])
    lines.append(f"| {split} | {len(subsets['semantic'])} | {mean('semantic','page_recall_at_3'):.1%} | {mean('hybrid','page_recall_at_3'):.1%} | {mean('semantic','reciprocal_rank'):.3f} | {mean('hybrid','reciprocal_rank'):.3f} |")
lines+=['','A development miss on the weight-vector direction motivated adding BM25. Lexical weights 0.35, 0.50 and 0.65 were compared on development questions; 0.50 and 0.65 tied, and 0.50 was selected before checking the held-out set. Page-bound chunking remained unchanged.',
        '', '## Answer and citation review','','Both systems generated all 30 answers with real local models. The baseline uses the Phase 2 prompt; the updated run uses hybrid ranking and a prompt asking for all requested parts and equivalent mathematical notation. This answer comparison changes both components; only the retrieval table above isolates ranking.',
        '', '| Rating | Baseline | Updated |', '| --- | ---: | ---: |']
counts={strategy:Counter(r['review']['rating'] for r in results if r['strategy']==strategy) for strategy in ['semantic','hybrid']}
for category in ['correct_complete','correct_abstention','partial','incorrect','unexpected_abstention','error']:
    lines.append(f"| {category} | {counts['semantic'][category]} | {counts['hybrid'][category]} |")
lines+=['', 'Ratings compare requested facts and conditions with the original lecture. Partial means an important requested part is missing or imprecise; incorrect includes unsupported additional claims. This is an assistant source-comparison review, not independent human annotation.',
        '', 'Both runs declined all six unanswerable questions. All emitted citation IDs resolved to supplied chunks. Neither result establishes that every claim is supported: the updated weight-vector answer correctly states perpendicularity but then adds a wrong formula. The C caveat also regressed to an unnecessary refusal.',
        '', '## Remaining cases to improve','','| Case | Updated rating | Finding |','| --- | --- | --- |']
for row in results:
    if row['strategy']=='hybrid' and row['review']['rating'] not in ('correct_complete','correct_abstention'):
        lines.append(f"| {row['id']} | {row['review']['rating']} | {row['review']['note']} |")
lines+=['', 'The data supports improved page retrieval on this lecture, not a guarantee of general factual accuracy. Additional lectures, independent review, harder distractors and repeated runs are needed for broader claims. Full generated answers and individual page metrics are in results.json. Raw source excerpts, PDFs, embeddings and user chats are excluded from this export.',
        '', '## Summary verification','','Free paraphrasing introduced formula and scaling errors in an early smoke test. The final summary implementation instead selects original lecture passages by ID, retaining source wording and physical-page citations. Section/page coverage is constrained, and combination uses bounded rounds. Its live check processes all 15 text-bearing pages, renders a cited original page and reopens the saved summary from SQLite. It does not prove exhaustive concept coverage or repair imperfect PDF extraction.','']
Path('evaluation/REPORT.md').write_text('\n'.join(lines))
print({key:dict(value) for key,value in counts.items()})
