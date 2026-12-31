# CollegeDimag on Vercel

Production: https://collegedimag.vercel.app

This deployable Node 24 web application lives alongside the original local
Python/Streamlit implementation. Vercel serves the responsive dark interface
and the serverless API. Gemini produces embeddings and grounded responses;
Ollama is not required for the hosted app.

## Features

- Subjects, PDF uploads, physical PDF page metadata and browser PDF reader.
- Overlapping chunks, cosine similarity plus BM25 reciprocal-rank fusion.
- Cited questions and follow-ups, with abstention when evidence is missing.
- Page-covered extractive lecture summaries and Markdown export.
- Past paper comparison and provisional rubric-based answer evaluation.
- Formula preview using locally served MathJax, with source-page buttons.
- Vector PDF export generated only after Download PDF. No LaTeX source download.
- Browser-local persistence, backup and restore; responsive desktop/mobile layout.

PDF extraction runs in the browser. Only text selected for a requested AI action
is sent to the API, except indexing, which sends all extracted passages for
embedding. Original PDF bytes stay in that browser. Exam PDFs are held in memory
for that analysis. Formula export sends the displayed formulas to the server.

Google's free-tier quota and data-use terms apply. An explicit first-use dialog
explains processing and the 18+ requirement. Uploaded materials must be suitable
for submission under Google's terms. Scanned PDFs require OCR first. Equations
embedded as images can be absent from extraction. Known, reviewed SVM lecture
profiles are matched only by exact file digest; other sheets use supported text
and should be checked against their sources. Citation ID validation does not
prove that every model-generated statement is correct.

## Storage and limits

Each browser/device has its own IndexedDB workspace. There is no shared account,
cloud database or automatic cross-device sync. Export a backup before clearing
site data or changing browsers. Backups include the PDFs and may be private.
Uploads: 25 MB and 500 pages per PDF; browser storage capacity varies. Papers:
up to three PDFs, at most 12 pages each, with a combined analysis limit of eight
excerpts/15,000 characters. Formula PDFs contain at most 40 equations.

## Vercel project settings

- Root Directory: `vercel-app` when connecting the containing GitHub repository.
- Framework: Other.
- Install: `npm ci` (or Vercel's automatic npm install).
- Build: `npm run build`.
- Output Directory: `public`.
- Node version: 24.x.
- Server-only Production environment variable: `GEMINI_API_KEY`.
- Optional overrides: `GEMINI_CHAT_MODEL` (default `gemini-3.5-flash-lite`),
  `GEMINI_EMBEDDING_MODEL` (default `gemini-embedding-001`).

Never prefix the key with PUBLIC or commit a .env file. Redeploy after changing
environment variables. Embedding-model changes require reindexing documents.
The current deployment was uploaded with Vercel CLI; GitHub automatic deployment
requires connecting the repository and setting the Root Directory above.

## Development and checks

Run `npm ci`, `npm run build`, and `npm test` in this folder. Use Vercel's local
Node runtime (`vercel dev`) with a local server-only key for development. Static
assets use browser modules and need an HTTP origin, rather than file://.

The build copies PDF.js and MathJax browser assets from pinned npm dependencies.
The API validates passage lengths, citations, rubric marks and formula notation.
MathJax converts safe LaTeX to vector SVG; PDFKit places it in the downloadable
PDF. This avoids installing a full LaTeX compiler in a serverless function.

This is a free-tier study prototype: quotas can interrupt long indexing or
summary jobs. It does not include accounts, persistent server-side storage,
per-user billing, or guaranteed service capacity. No private course files,
model weights, API keys or browser workspaces belong in the deployment source.
