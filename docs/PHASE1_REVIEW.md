# Phase 1 review

The original 75 tests passed. A deeper review reproduced 15 failing edge-case
checks across six areas, now fixed with regression coverage:

- High overlap settings could violate the requested chunk overlap.
- Index metadata accepted invalid types, including boolean page numbers.
- Mutating an index could silently drop chunks during search or save an invalid index.
- Cosine normalization overflowed or underflowed for finite nonzero vectors.
- Malformed OpenAI response shapes could escape as uncaught attribute errors.
- Model-written inline citation markers could bypass structured citation validation
  or be displayed twice. Unvalidated markers now fail closed; valid duplicates
  are normalized before the app adds citations.

Validation: 90 tests passed. The real local SVM smoke test passed a cited
maximum-margin answer and an unrelated-question abstention. Existing limitations
remain: no OCR, imperfect extraction of complex layouts/formulas, and no universal
proof that every generated claim is supported. These are documented limitations,
not claims that this review can establish that all possible bugs are absent.
