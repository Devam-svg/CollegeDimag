# SVM evaluation results

30 questions on one 16-page lecture: 24 answerable, 6 unanswerable. Physical PDF pages are 1-based.

## Retrieval-only comparison

Gold-page recall@3 is the fraction of expected pages appearing in the first three results. MRR@3 uses the first expected page. These are page-label metrics, not semantic correctness scores.

| Split | Answerable cases | Semantic recall@3 | Hybrid recall@3 | Semantic MRR@3 | Hybrid MRR@3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| dev | 16 | 93.8% | 100.0% | 0.833 | 0.896 |
| holdout | 8 | 100.0% | 100.0% | 0.917 | 0.938 |

A development miss on the weight-vector direction motivated adding BM25. Lexical weights 0.35, 0.50 and 0.65 were compared on development questions; 0.50 and 0.65 tied, and 0.50 was selected before checking the held-out set. Page-bound chunking remained unchanged.

## Answer and citation review

Both systems generated all 30 answers with real local models. The baseline uses the Phase 2 prompt; the updated run uses hybrid ranking and a prompt asking for all requested parts and equivalent mathematical notation. This answer comparison changes both components; only the retrieval table above isolates ranking.

| Rating | Baseline | Updated |
| --- | ---: | ---: |
| correct_complete | 16 | 18 |
| correct_abstention | 6 | 6 |
| partial | 4 | 4 |
| incorrect | 0 | 1 |
| unexpected_abstention | 4 | 1 |
| error | 0 | 0 |

Ratings compare requested facts and conditions with the original lecture. Partial means an important requested part is missing or imprecise; incorrect includes unsupported additional claims. This is an assistant source-comparison review, not independent human annotation.

Both runs declined all six unanswerable questions. All emitted citation IDs resolved to supplied chunks. Neither result establishes that every claim is supported: the updated weight-vector answer correctly states perpendicularity but then adds a wrong formula. The C caveat also regressed to an unnecessary refusal.

## Remaining cases to improve

| Case | Updated rating | Finding |
| --- | --- | --- |
| svm-04 | incorrect | Correctly states perpendicularity, then adds an incorrect formula: magnitude of w divided by norm(w). |
| svm-09 | partial | Still gives the worked-example vectors rather than the general definition. |
| svm-13 | partial | Still omits numeric margin width 2. |
| svm-22 | partial | Mentions slack and its nonnegativity, but omits the new relaxed inequality requested. |
| svm-23 | unexpected_abstention | Regression: the C caveat is present on page 13, but the model declines. |
| svm-26 | partial | Identifies losses and output types, but loosely attributes outputs to the loss function and omits sigmoid. |

The data supports improved page retrieval on this lecture, not a guarantee of general factual accuracy. Additional lectures, independent review, harder distractors and repeated runs are needed for broader claims. Full generated answers and individual page metrics are in results.json. Raw source excerpts, PDFs, embeddings and user chats are excluded from this export.

## Summary verification

Free paraphrasing introduced formula and scaling errors in an early smoke test. The final summary implementation instead selects original lecture passages by ID, retaining source wording and physical-page citations. Section/page coverage is constrained, and combination uses bounded rounds. Its live check processes all 15 text-bearing pages, renders a cited original page and reopens the saved summary from SQLite. It does not prove exhaustive concept coverage or repair imperfect PDF extraction.
