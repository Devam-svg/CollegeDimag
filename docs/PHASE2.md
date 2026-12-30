# Phase 2: the local study app

Run `sh scripts/run_app.sh` from the project folder, then open
http://127.0.0.1:8501. Leave the Terminal running. If Ollama is stopped, start it
in another Terminal with `sh scripts/start_ollama.sh`; use
`COLLEGEDIMAG_CPU_ONLY=1 sh scripts/start_ollama.sh` when Metal is unavailable.
Neither server starts automatically after a reboot.

## What you can do

Create a subject, select it, add one or more PDFs, and ask questions. Uploading
more PDFs adds to the existing subject. Identical file contents are detected
without embedding them again. Different PDFs can share a filename: internal
document IDs distinguish them, including in citation previews.

The app saves questions and answers automatically. Follow-up questions referring
to earlier answers are rewritten into standalone questions before retrieval;
only the selected subject's recent answered turns supply that context. Rewriting
and generation both use the local model and can be imperfect.

Select a citation button to see the original page and the exact retrieved
excerpt. Download the original PDF from the reader. Remove a PDF with its
confirmation checkbox; subsequent questions exclude it. Saved conversations
retain their excerpts, but previews explain when the original was removed.
Clear the conversation separately if you also want those saved excerpts removed.

Uploads must be readable, unlocked PDFs with at most 500 pages and 25 MB per
file. Image-only PDFs need OCR first. An interrupted or failed upload can be
retried by adding the same file again. Model failures are shown without inventing
an answer, and do not replace a working subject index.

## Where the data lives

Code, the virtual environment, and the existing Ollama runtime/model downloads
remain in the project. App documents, SQLite records, and subject indexes live
in `~/Library/Application Support/CollegeDimag`, outside the Desktop cloud sync
folder. Set `COLLEGEDIMAG_DATA_DIR` before launching to choose another location.
This is separate from Phase 1's CLI index at `data/index.json`.

Updates save a new index first and then publish its path with the document's
ready status in one SQLite transaction. A subject lock serializes changes.
Questions read a consistent index snapshot and reject their answer if documents
change while the model is answering. Successful updates remove obsolete index
snapshots so deleted documents don't accumulate there. A crash before publication
may leave an unused snapshot; the next successful update cleans it up. SQLite
connections are short-lived; no connection is shared across browser sessions.

The app binds to this Mac at `127.0.0.1`. There are no accounts or internet hosting.
PDF contents and questions go to local Ollama. Existing OpenAI CLI support is
separate; the browser app never falls back to it. Streamlit usage telemetry is
disabled by the launcher.

## Learn the implementation

1. `app.py` displays widgets. Streamlit reruns this file when a widget changes.
   Session state holds the selected subject and citation; durable history belongs
   in SQLite so closing a browser tab doesn't erase it.
2. `collegedimag/workspace.py` coordinates storage and the Phase 1 engine.
   Follow `upload`: validate PDF → preserve physical page metadata → chunk →
   embed only the new document → publish a merged index.
3. Follow `ask`: optionally resolve a follow-up → retrieve three excerpts →
   generate and validate citations → check the index revision → save the turn.
   Prompt sources contain readable evidence, not internal document identifiers
   or numerical similarity scores. The saved answer still retains that metadata
   for the source reader.
4. `source_pdf` verifies the document and physical page, then uses PyMuPDF to
   render a bounded-size PNG. Deleted documents keep their saved text excerpts
   in historical answers, not their rendered pages.
5. `tests/test_workspace.py` checks persistence, subject isolation, duplicate and
   same-name PDFs, failed updates, deletion, follow-ups, concurrent changes,
   and source access. `tests/test_app.py` exercises subject creation, citation
   selection, deleted-source handling, and subject switching using Streamlit's
   AppTest harness.

Try tracing one question from the chat input through `Workspace.ask` to
`answer_question` and back. Then explain why PDF filenames alone aren't safe
identifiers, and why a failed embedding request must never replace an index.

## Verification and limits

The complete suite passes 119 tests, including the Phase 1 regression checks.
The local HTTP homepage and health endpoint return 200. Streamlit AppTest checks
interface behavior; no full visual browser inspection was available.

Real EmbeddingGemma/Gemma 3 checks passed on the supplied 16-page SVM lecture:
15 chunks, a cited maximum-margin answer, rendered citation page, saved history
reopened from SQLite, a follow-up answer, and unrelated-question abstention.
During development, a five-excerpt prompt with unnecessary metadata produced an
irrelevant answer to a gardening question. The app now uses three excerpts and
passes only evidence metadata to the model; both that original question and the
Phase 1 unrelated-question check passed after the change. This is a smoke test,
not a measured guarantee of answer accuracy or abstention.

Repeat the CLI smoke test with `.venv/bin/python scripts/verify_local.py`.
`scripts/verify_phase2.py` seeds the IML subject and adds live validation questions
to its saved history; it uses the installed local models and may take a while.
Detailed live outputs stay in ignored `data/phase2-validation.json`.

The Phase 1 five-day roadmap remains PDF extraction, chunking, embeddings,
cosine retrieval, then LLM answers with citations. Phase 2 adds the interface and
persistence around that engine. OCR, authentication, deployment, large-scale
vector search, and measured evaluation remain outside these phases.
