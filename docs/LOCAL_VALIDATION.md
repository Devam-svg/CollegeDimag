# Local-provider validation

Date: 14 December 2026. Status: Phase 1 local pipeline verified.

## Installed and verified

- Official Ollama v0.40.22, with the runtime archive checked against its pinned SHA-256.
- EmbeddingGemma: 307.58M parameters, BF16, 768-dimensional embeddings.
- Gemma 3 4B: 3.9B parameters, Q4_K_M, including its supporting projector component.
- All three model-weight blobs passed their official Ollama SHA-256 checks before registration.
- CPU mode works with `COLLEGEDIMAG_CPU_ONLY=1`; cloud features are disabled.

Model blob checksums:

```text
Embedding: 0800cbac9c2064dde519420e75e512a83cb360de3ad5df176185dc69652fc515
Language:  f06e91e18fc74295d0c781bf91622508c75655e2c18ed869d52447ffe1e667e1
Projector: 7a50f9607a47389c028f2598c1f2d3e23b61913b4ce3c4a9eaaca62de1b9e098
```

## Real PDF checks

The 16-page SVM lecture produced 15 nonempty chunks. The saved index records
provider `ollama`, model `embeddinggemma`, and 768-dimensional vectors.

| Question | Verified result | Cited PDF pages |
| --- | --- | --- |
| What is the maximum margin principle? | Answer with margin geometry and optimization objective | 7, 9, 10 |
| What are support vectors? | Answer with source citations through the CLI | 8 |
| How should I grow tomatoes indoors? | Abstained; no supporting context | None |
| Who invented SVM and in what year? | Abstained; the retrieved slides do not supply these facts | None |

The maximum-margin answer was checked against the extracted source text:
page 7 describes margin geometry, page 9 supplies the optimization objective
and constraints, and page 10 contains a worked example. These are smoke checks,
not an accuracy benchmark or a guarantee for all future questions.

The live test exposed inconsistent decisions with a negatively named boolean
in model output. The generation contract now asks for a brief evidence summary
and explicit `answer`/`abstain` status. The app still exposes its existing
`insufficient_context` boolean to callers. Unknown citations, malformed responses
and contradictory abstentions fail closed.

## Tests and environment

- 75 automated tests passed; five existing SWIG deprecation warnings remain.
- The real smoke-test script passed its supported-answer and unrelated-question assertions.
- CLI checks ran with `OPENAI_API_KEY` removed from the subprocess environment.
- Python, pip and pytest work after activating the environment at the moved project location.
- Git's full object-integrity check passed.
- Temporary range-download files were removed after model verification.

Re-run `.venv/bin/python scripts/verify_local.py` with Ollama running. Local
results and lecture excerpts remain under ignored `data/local-validation.json`;
CLI examples are in `data/cli-support-vectors.json` and
`data/cli-missing-history.json`. PDFs, indexes, weights and credentials are not
tracked by Git.

## Limits

The machine has 16 GiB RAM and macOS 26.2. Metal initialization in this execution
session failed to create a command queue. Explicit CPU selection resolved it;
this does not establish a Mac hardware fault. CPU generation is slower than GPU
inference. The server is not installed as an automatic login service.

Scanned PDFs still need OCR. Complex layouts and formulas can extract imperfectly.
Citation-ID validation cannot prove factual support for every generated claim.
The optional OpenAI adapter has mocked transport tests; no paid live OpenAI test
was performed. The default, verified workflow requires no OpenAI key or credits.
