# Hosted verification — 31 December 2026

Production URL: https://collegedimag.vercel.app

The production deployment was checked using a fresh browser session and small,
synthetic academic PDFs. No private lecture PDFs were used for these checks.

- Gemini embedding request: HTTP 200, one vector with 768 dimensions.
- Cited Q&A: indexed a PDF and answered the maximum-margin question with page 1.
- Citation reader: rendered the original PDF page in a canvas.
- Responsive layout: 1440 × 1000 desktop and 390 × 844 mobile browser viewports;
  mobile document width equalled viewport width, without horizontal overflow.
- First-use AI dialog: usable before indexing and explicit cancellation supported.
- Lecture summary: generated and saved cited passages and an overview.
- Formula sheet: rendered mathematical preview before requesting a PDF.
- PDF download: generated successfully from the live API; exported page visually
  inspected after rasterization, with formula, note and source-page reference.
- Rubric feedback: returned 10/10 provisional marks on the matching synthetic
  answer and rubric, with a source citation. This checks workflow, not grading
  calibration or general agreement with human assessors.
- PYQ comparison: identified two repeated topics across two supplied exam papers,
  citing each paper. This checks observed-topic analysis, not exam prediction.
- Unrelated question: returned an insufficient-evidence abstention.
- Persistence: subject, PDF and conversation survived a page reload.
- Backup export: downloaded a browser workspace including its PDF and vectors.
- Node unit tests: five passed (chunk offsets/page metadata, hybrid retrieval,
  citation validation, invalid request rejection, safe mathematical PDF export).

A temporary Gemini server failure occurred during testing. One retry was added
for upstream 500/502/503/504 responses. Quota errors are shown to users and are
not retried automatically. No throughput, physical-device Safari, full-course
hosted accuracy, multi-user load or account synchronization claim is made.
The existing Python evaluation reports concern the local implementation.
