# CollegeDimag multi-subject benchmark

54 questions across three subjects. The Machine Learning set uses the existing SVM lecture (30 questions). Operating Systems and Discrete Mathematics each use 12 questions paired with three pages of short, original benchmark notes. The authored sets are controlled checks and do not represent independent lecture collections.

## Retrieval

The same local EmbeddingGemma model was used for semantic and hybrid search. Keyword search used BM25. All configurations retrieved up to five chunks and used the same page labels. Recall is the share of relevant pages present among those chunks. MRR measures how early the first relevant page appears. The six SVM abstention cases have no relevant page, so retrieval metrics cover 48 questions. Ranking times in the JSON exclude embedding and generation.

| Subject | Chunk chars | Keyword recall / MRR | Semantic recall / MRR | Hybrid recall / MRR |
| --- | ---: | ---: | ---: | ---: |
| Machine Learning | 240 | 0.958 / 0.833 | 1.000 / 0.748 | 0.958 / 0.799 |
| Machine Learning | 600 | 0.958 / 0.896 | 0.958 / 0.889 | 1.000 / 0.927 |
| Machine Learning | 1200 | 0.958 / 0.931 | 0.958 / 0.861 | 1.000 / 0.910 |
| Operating Systems | 240 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| Operating Systems | 600 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| Operating Systems | 1200 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| Discrete Mathematics | 240 | 0.917 / 0.917 | 1.000 / 1.000 | 1.000 / 1.000 |
| Discrete Mathematics | 600 | 0.917 / 0.917 | 1.000 / 1.000 | 1.000 / 1.000 |
| Discrete Mathematics | 1200 | 0.917 / 0.917 | 1.000 / 1.000 | 1.000 / 1.000 |

For SVM, 600-character hybrid chunks retrieved every labeled page and ranked it earlier on average than 1,200-character hybrid chunks. At 1,200 characters keyword search had higher MRR but missed a labeled page. Operating Systems hit the ceiling for all settings, so those questions cannot distinguish the methods.

## Answer samples

Gemma 3 4B answered one question per subject and chunk size with hybrid retrieval. All nine responses contained the expected core fact on review. The 240-character TLB answer also included related details beyond the question. Elapsed times ranged from 6.7 to 9.6 seconds in this run, including generation with cached query embeddings. These nine answers are a spot check, not a correctness score for the 54-question set. The earlier Phase 3 report retains the detailed refusals and error review.

Run the benchmark from the checkout with `scripts/benchmark_courses.py`. The optional `--answer-sample` flag adds the nine live model responses. The tracked results contain metrics and answer samples. Original course PDFs and raw benchmark output remain local.

## Exam preparation

Open **Exam preparation** in the subject workspace. **Analyse PYQs** uses the supplied text PDFs and cites paper pages. **Evaluate answer** takes a question, student answer, rubric and maximum marks, then uses the subject notes for provisional feedback. **Formula sheet** builds a revision sheet of reusable formulas with page links and LaTeX PDF export.

I checked past-paper analysis with two locally generated exam PDFs, grading with the existing SVM lecture in an isolated workspace, and formula export data with a rendered PDF citation. Scanned papers require readable text before analysis. Formula extraction can omit expressions laid out as images or split across lines.
