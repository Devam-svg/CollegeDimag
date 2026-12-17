# Understand your Phase 1 implementation

Start at `collegedimag/__main__.py`: it chooses a command and calls the relevant
stage. Follow one lecture PDF through these stages before changing parameters.

## Day 1 — extraction

`extract_pdf_pages` opens a document in a context manager, checks that it is a PDF
and does not need a password, then records text, filename and physical page
number. Keeping empty records means page 7 never becomes page 6 just because an
earlier page is blank. Python's `TypedDict` describes dictionary keys for readers
and type checkers; it does not enforce types at runtime.

Task: compare page 2's extracted SVM text against the slide. Identify one place
where positional sorting changes reading order. Explain why RAG cannot recover
a missing equation that was never extracted.

## Day 2 — chunks

A whole PDF is too broad a retrieval unit. `chunk_pages` creates bounded windows
within each page. By default windows contain up to 1200 characters and repeat
150 characters across adjacent windows. It prefers a whitespace boundary near
the end of a window, reducing split words. Offsets point into the original page
text; a stable hash identifies each chunk. Blank pages produce no chunks.

Task: inspect with `--chunk-size 600 --overlap 100`. Compare chunk counts and
read two adjacent windows. Describe the cost/retrieval tradeoff of more overlap.

## Day 3 — embeddings

An embedding model maps text to a numerical vector. Similar meanings tend to
produce nearby vectors; there is no single interpretable coordinate meaning
"SVM". The local provider batches requests to Ollama on this Mac. The OpenAI option
restores input order using response indices. The index validates vector counts,
dimensions and finite values, and records the provider used.
The same model must embed both documents and questions. A changed model requires
rebuilding the index. A JSON file stores vectors beside the chunks and metadata.

Task: open a locally generated index and find a chunk's source, page and vector.
Do not commit the index. Explain why a query embedding from another model is
incompatible even if it happens to have the same number of coordinates.

## Day 4 — cosine similarity

For vectors a and b, cosine similarity is dot(a,b) / (length(a) * length(b)).
It compares directions, so scaling a vector alone does not change the score.
`retrieval.py` implements the formula and ranks scores from largest to smallest.
Zero and non-finite vectors are rejected. This is exact linear search over a
small collection, requiring no vector database or LangChain.

Task: calculate cosine for [1,0] versus [1,0], [0,1] and [-1,0]. Then search
three paraphrases of one question using your real index and compare pages.

## Day 5 — retrieval-augmented generation

The question is embedded, its top-K chunks are retrieved, and these chunks enter
the generation prompt with IDs such as S1. The model returns structured claims
with source IDs. The app validates IDs and renders the exact filename/page from
stored metadata instead of trusting a model-invented page number. The model first summarizes what the evidence covers, then chooses an explicit
`answer` or `abstain` status. The app maps abstention to its public
`insufficient_context` flag. No results means no
generation call. Search alone is useful to debug an incorrect answer.

Task: ask one supported question, a paraphrase and one unrelated question.
Record the retrieved pages, check each factual claim against them, and note
whether an abstention was appropriate. Citation validity and citation support
are different properties; explain an example where an existing page is cited
but does not support the answer.

## Tests and Git

Read `tests/test_pdf_extractor.py` first, then `tests/test_phase1.py`. The latter
uses a deliberately simple two-dimensional provider only as a test fixture.
It is not a replacement for real semantic embeddings. Mock HTTP tests check the
API boundary without credentials; live API behavior and semantic quality still
need evaluation with actual models and course questions.

Run `.venv/bin/python -m pytest -q`. Use `git diff` to understand a change,
`git add <paths>` to stage it, and `git commit` to save a snapshot. Ignoring a
file does not untrack an already committed file. Never commit keys or lecture
PDFs you do not intend to publish.

## Local inference versus a hosted API

`OllamaProvider` implements the same `embed` and `generate` interface as the
OpenAI provider. Everything after those calls (indexing, ranking and citation
checks) works the same way. Only the inference engine changes. A locally running
model still exposes an HTTP API, but the request goes to your own computer.
Model downloads require internet; local inference does not consume OpenAI credits.
A smaller local model can make more mistakes than a stronger hosted model: inspect
the retrieved excerpts and verify each claim against the cited slide.

Task: run the same SVM question using `search` and `ask`. Explain which step
finds relevant material and which step writes the final answer. Then ask an
unrelated question and check whether the model abstains appropriately.
