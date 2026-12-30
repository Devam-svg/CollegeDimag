# Phase 3: evaluation, retrieval and cited lecture summaries

This phase adds only answer evaluation, retrieval improvements, lecture summaries,
and the requested dark theme. There are no flashcards, quizzes or practice mode.

## Use the app

Run `sh scripts/run_app.sh` and open http://127.0.0.1:8501. The app uses a dark
navy background, lighter panels, pale text and violet accents. Streamlit's native
widgets receive the dark theme through `.streamlit/config.toml`; the interface
stylesheet also covers the sidebar, conversation cards and citation buttons.

Choose **Ask your notes** for the saved conversation, or **Lecture summaries**
to choose a PDF and generate its summary. The summary contains an overview and
notes for successive page ranges. Citation buttons open the same original-page
reader used by chat. Summaries are saved in SQLite, survive restart, and can be
downloaded as Markdown with page references. Removing a PDF also removes its
saved summary. Old chat excerpts remain until you clear the conversation.

## How summaries work

Early tests of free paraphrasing reversed the scaling property of functional
margin and altered the SVM optimization formula. The final implementation uses
an **extractive** method: PyMuPDF's text is split into complete bullet blocks,
and the model selects identifiers of important passages. Summary extraction uses
PDF content-stream order, which preserved slide columns better than spatial
sorting in the supplied lecture. The app displays those
passages using the original extracted wording, with whitespace normalized.
The model cannot replace their formulas or invent new summary sentences.

Each text section is processed. Structured selections require representation
from different pages, preventing the model from choosing only the earliest
facts. A second selection assembles the overview from those validated section
passages. Larger lectures use multiple bounded combination rounds, rather than
sending the entire lecture into one model context. Page ranges describe pages
processed, not a guarantee that every idea appears in the condensed summary.

The original extraction can still be imperfect, particularly with columns,
mathematics and diagrams. Some selected passages can contain interleaved column
text or refer to neighboring formulas. The original-page reader is the source
of truth. This is a cited condensation of lecture wording, not a freely written
explanation or a guarantee of complete topic coverage.

## Evaluation

`evaluation/svm_questions.json` contains 30 questions grounded in the supplied
SVM lecture: 24 answerable and 6 requiring abstention, with expected answers and
physical PDF page numbers. There are 18 development and 12 held-out cases.
The lecture itself is private and remains outside Git.

The development set identified a semantic retrieval miss on the direction of
the weight vector. BM25 keyword ranking is now fused with cosine ranking using
weighted reciprocal ranks. The weights were compared on the development cases;
0.5 was chosen over 0.35, with 0.65 giving the same development metrics. The
held-out cases were checked after that choice. Existing page-bound chunking was
retained: these failures did not demonstrate a need to change its boundaries.

`evaluation/reviews.json` binds each reviewed rating to its exact answer text and
citations; regenerated answers must be reviewed again before publishing correctness
ratings. `evaluation/results.json` records the real answers, page references, errors,
retrieval metrics and source-comparison reviews. Read `evaluation/REPORT.md` for
the measured results and remaining failure cases. Citation-ID validity and
matching a gold page are separate from factual support; neither proves that an
answer is correct. The source-comparison review is an assistant review against
the supplied slides, not independent human annotation or a model-quality guarantee.
This small evaluation covers one lecture and cannot establish general accuracy.

Run the repeatable evaluation from the project root:

```bash
# Retrieval only, with cached local question embeddings
.venv/bin/python scripts/evaluate.py --strategies semantic hybrid --output data/retrieval-run.json

# Real local answers; progress is saved after each case and can be resumed
.venv/bin/python scripts/evaluate.py --answers --strategies semantic hybrid --output data/answer-run.json

# Repeat the saved-summary and source-page check
.venv/bin/python scripts/verify_summary.py
```

The semantic baseline uses the saved Phase 2 prompt in
`evaluation/baseline_prompt.txt`. The hybrid answer run uses the current prompt,
which asks for every requested part and recognizes equivalent mathematical
notation. The retrieval-only comparison isolates the ranking change; answer
comparisons evaluate both retrieval and prompt changes together. Raw cosine
scores stay cosine scores even when hybrid fusion changes result order. They
are not confidence estimates. The CLI accepts `--retrieval semantic` or
`--retrieval hybrid`; its default and the app's default are hybrid.

## Learn the changes

- `lexical.py`: Unicode tokenization, BM25 term weights and reciprocal-rank fusion.
- `retrieval.py`: shared validation, semantic ranking, optional hybrid fusion.
- `summarization.py`: source passages, constrained selection, bounded combination,
  citation validation and Markdown export.
- `workspace.py`: summary persistence, cache version/model checks, subject isolation
  and protection against document changes during generation.
- `scripts/evaluate.py`: repeatable paired evaluation with resumable results.
- `tests/test_phase3.py` and `tests/test_app.py`: retrieval and summary behavior,
  persistence, invalid IDs, concurrent changes and the summary citation interface.

No new model download, API key or hosted service is required. GPU inference was
also verified in the unrestricted session; CPU fallback remains available when
Metal cannot initialize. Leave Ollama and Streamlit running while using the app.

## Final checks

134 tests pass. Streamlit AppTest also opened the actual saved SVM summary and
its original-page citation without exceptions. The local health endpoint returns
HTTP 200 and the configured theme is dark. No full visual browser inspection
was available; interface behavior was checked through AppTest.
