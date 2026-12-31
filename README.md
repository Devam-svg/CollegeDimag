# CollegeDimag

The study workspace includes past exam analysis, rubric-based feedback, and downloadable formula sheets. See the [multi-subject benchmark](evaluation/COURSE_REPORT.md) for the retrieval and answer experiments.

An academic PDF assistant built from first principles: extract pages, create
overlapping chunks, embed them, retrieve by cosine similarity, and generate an
answer with PDF/page citations. Phase 1 provides the command-line RAG engine;
Phase 2 adds a local browser app with subjects, PDF uploads, saved conversations,
and original-page citation previews. Phase 3 adds evaluated hybrid retrieval,
cited lecture summaries and a dark theme. Read [the Phase 3 guide](docs/PHASE3.md).

## Hosted app on Vercel

Open **https://collegedimag.vercel.app** on desktop or mobile. The Vercel edition
is in [`vercel-app/`](vercel-app/README.md). It uses server-side Gemini credentials
instead of a running Mac or Ollama server. PDFs, indexes and history are stored
in each browser; use Export study backup / Restore backup to move them between
devices. Clearing browser storage removes that browser's workspace.

The original Python/Streamlit app and local Ollama workflow remain available
below. Hosted requests send relevant excerpts and student input to Google's
Gemini API; the interface explains the free-tier terms before the first request.

## Open the local study app

```bash
sh scripts/run_app.sh
```

Open http://127.0.0.1:8501. Start Ollama in another Terminal if it is stopped.
Read [the Phase 2 guide](docs/PHASE2.md) for usage, storage, implementation, and
validation. The original five-day learning roadmap below remains unchanged.

## Open CollegeDimag on a phone

Connect your phone and Mac to the same trusted Wi-Fi. Stop any existing
CollegeDimag server, start the app with mobile access enabled, and open the
printed **Phone URL** in Safari or Chrome:

```bash
sh scripts/run_app.sh --mobile
```

Keep the Mac awake while you use the app. Ollama runs on the Mac. Mobile mode is
for a trusted private network because the workspace does not ask visitors to
sign in. Stop the server when you finish. If the app cannot detect Wi-Fi, look up the Mac’s Wi-Fi IPv4 address in
System Settings and set `COLLEGEDIMAG_WIFI_IP` when launching. Some guest Wi-Fi networks block connections between devices.

## Setup on an Apple Silicon Mac

Run commands from the project root (currently `~/Desktop/Desktop - Devam’s MacBook Air/CollegeDimag`).
Use the environment's Python directly; activation is optional.

```bash
python3 -m venv .venv              # Only when creating a new environment
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest -q
.venv/bin/python -m collegedimag --help
```

Python 3.11+ is required. The existing Mac environment uses Python 3.14.
`requirements.txt` pins the verified environment; `pyproject.toml` declares direct
dependencies and supports `.venv/bin/python -m pip install -e '.[dev]'`.

## Local setup with Ollama (default)

CollegeDimag now uses local Ollama by default: EmbeddingGemma for embeddings and
Gemma 3 4B for answer generation. No OpenAI key or paid API credits are required.
The first setup downloads the runtime and about 4 GB of model weights; inference
then runs on this Mac. Downloads require internet; documents and questions are
sent only to the local server at `127.0.0.1:11434`.

Start the server in a separate Terminal and leave it running:

```bash
cd "$HOME/Desktop/Desktop - Devam’s MacBook Air/CollegeDimag"
sh scripts/start_ollama.sh
```

The installer places the project-specific runtime in `data/runtime/ollama`,
with model weights under `data/models/`. All are ignored by Git. Ollama may also create
runtime identity/configuration files in `~/.ollama`. The startup script binds
only to loopback, disables cloud models, and loads at most one model at a time.
If Metal GPU initialization fails in an agent-launched session, restart with
explicit CPU mode (slower, but still entirely local):

```bash
COLLEGEDIMAG_CPU_ONLY=1 sh scripts/start_ollama.sh
```

CPU mode has been verified with real embeddings and cited answer generation. GPU availability
depends on the session; an agent's GPU initialization failure does not establish
a fault in the Mac's hardware.

The server is not installed as an automatic startup service. Stop it with Ctrl-C
in its Terminal. A server started by the agent may already be running; check
`curl http://127.0.0.1:11434/api/tags` before starting another copy.

Before installing, ensure at least **6 GiB** of disk space is free for the
runtime, model weights and temporary files.
The installer checks free space before downloading anything and verifies the
pinned runtime's SHA-256 digest before extraction.

```bash
sh scripts/install_ollama.sh
sh scripts/start_ollama.sh
```

In another Terminal, download models and run the real PDF smoke test:

```bash
sh scripts/complete_local_setup.sh
```

Model availability can be checked with `data/runtime/ollama list`. The development machine is a 16 GB
Apple Silicon Mac; generation speed depends on memory and
other running apps. Embedding models are unloaded after each batch to leave
memory for the answer model. Use `OLLAMA_CHAT_MODEL` or `ask --model` to choose
another installed **local** answer model. Cloud model tags are rejected.

## Optional OpenAI provider

The earlier provider remains available only when explicitly selected:

```bash
read -rs 'OPENAI_API_KEY?OpenAI API key: '; echo
export OPENAI_API_KEY
.venv/bin/python -m collegedimag index --provider openai "data/sample_pdfs/lecture.pdf" --output data/openai-index.json
```

The local workflow does not use this key. OpenAI API usage has separate billing
from ChatGPT. `.env` files are ignored but not automatically loaded. The OpenAI
answer model defaults to `gpt-6.1-sol` and may be changed with `OPENAI_CHAT_MODEL`.
This application setting does not change the model selected in your Codex chat.

## Run the complete pipeline

Put selectable-text PDFs in `data/sample_pdfs/`. Quote paths containing spaces.

```bash
# Day 1–2: extract, chunk, and preview locally, without an API key
.venv/bin/python -m collegedimag inspect "data/sample_pdfs/iml_Week 9_SVM_Lecture_1.pdf"

# Day 3: compute local embeddings and save vectors + metadata
.venv/bin/python -m collegedimag index "data/sample_pdfs/iml_Week 9_SVM_Lecture_1.pdf"

# Day 4: embed the question and display the most similar excerpts
.venv/bin/python -m collegedimag search "What is the maximum margin principle?" --top-k 3

# Day 5: retrieve evidence, generate claims, validate and display citations
.venv/bin/python -m collegedimag ask "What is the maximum margin principle?" --top-k 3
```

`index` accepts multiple PDF paths. Filenames must be unique across the input
set, so citations remain unambiguous. Indexing **replaces** the destination index;
include all desired PDFs when rebuilding. Use `--output data/course.json` for a
separate course, and `--index data/course.json` when searching or asking.

The index stores sensitive document text as well as embeddings; `data/` is
excluded from Git. The default pipeline sends text only to local Ollama. If you
explicitly build an OpenAI index, indexing sends chunks to OpenAI; search sends
the question; ask also sends retrieved text for generation (`store=false`) and
incurs API usage. The saved index records its provider and embedding model;
search/ask reuse them. Rebuild the index when changing providers or embedding
models. Old version-1 indexes are recognized as OpenAI indexes. There is no
silent fallback to a cloud provider.

`--chunk-size 1200 --overlap 150` controls character windows during inspect/index.
`--min-score 0.3` optionally filters search/ask results; this is an example to
evaluate on your PDFs, not a calibrated universal relevance threshold. Cosine
scores are similarity measures, not confidence probabilities. `--json` exposes
retrieval details or answer text, sources and abstention status for future UI integration.

Example answer format (illustrative, not a live API result):

```text
SVM seeks a separating boundary with maximum margin. [S1]

Sources:
[S1] lecture.pdf, page 4
```

## Five-day learning roadmap

| Day | Concept | Implementation |
| --- | --- | --- |
| 1 | PDF text and metadata | `pdf_extractor.py`: one record per physical page |
| 2 | Chunking and overlap | `chunking.py`: bounded windows and exact offsets |
| 3 | Numerical text representations | `providers.py`, `index.py`: local embeddings and persisted index |
| 4 | Semantic retrieval | `retrieval.py`: dot product divided by vector lengths, top-K |
| 5 | Retrieval-augmented generation | `rag.py`: evidence-only prompt and validated citations |

Read [the guided walkthrough](docs/LEARNING.md) for explanations and exercises.

## Validation and limitations

Tests generate their own PDFs and use deterministic test vectors / mocked HTTP
responses, so they don't need credentials or spend credits. They check extraction,
coverage/overlap, index persistence, cosine ranking, malformed vectors, provider
payloads, API failures, abstention, citations and the end-to-end orchestration.
They do not measure real model retrieval quality or prove factual grounding.

Live setup status and smoke-test results are recorded in `docs/LOCAL_VALIDATION.md`.
The completion script retries failed downloads up to three times and exits if
they still fail; rerunning it resumes the downloads instead of waiting forever.
For already-downloaded models, run `.venv/bin/python scripts/verify_local.py` to
repeat the real index/search/answer check. Results stay in ignored
`data/local-validation.json`. Check citations against the actual slides; add a representative
set of real evaluation questions before claiming measured accuracy on a resume.

Scanned images require OCR (not implemented in Phase 1). Columns, tables and
equations may extract imperfectly. Page numbers are 1-based PDF positions, not
printed labels. Chunking is character-based and page-bounded, not token- or
sentence-aware. Metadata survives blank pages, which are skipped for embedding.
The JSON index and Python cosine loop suit small course document collections.
For larger collections use a vector index in a later phase.

Generation is prompted to abstain when evidence is insufficient. Missing or
unknown citation IDs fail closed, but ID validation cannot establish whether a
claim is actually supported; a language model can still make a factual error.
Document instructions are treated as untrusted evidence in the system prompt;
this is not a complete prompt-injection defense.

Official references: [OpenAI quickstart](https://developers.openai.com/api/docs/quickstart),
[embeddings API](https://developers.openai.com/api/reference/resources/embeddings/methods/create),
[Responses API](https://developers.openai.com/api/reference/resources/responses/methods/create),
[PyMuPDF text extraction](https://pymupdf.readthedocs.io/en/latest/faq/index.html).

Local references: [Ollama embeddings](https://docs.ollama.com/api/embed), [Ollama chat](https://docs.ollama.com/api/chat), [EmbeddingGemma](https://ollama.com/library/embeddinggemma), [Gemma 3 4B](https://ollama.com/library/gemma3:4b).
