from types import SimpleNamespace

import pymupdf
import pytest

from collegedimag.chunking import chunk_pages
from collegedimag.exam import analyse_papers, grade_answer
from collegedimag.formula_sheet import formula_entries, safe_math
from collegedimag.index import DocumentIndex
from collegedimag.providers import ProviderError


def test_paper_analysis_preserves_paper_boundaries_and_citations():
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((40, 50), "Explain page replacement.")
        content = pdf.tobytes()
    provider = SimpleNamespace(generate=lambda *_: {
        "status": "answer", "evidence_summary": "A question on memory.",
        "claims": [{"text": "The paper asks about page replacement.", "source_ids": ["S1"]}],
    })
    answer = analyse_papers([("2024.pdf", content)], provider)
    assert [(source["source"], source["page_number"]) for source in answer.sources] == [("2024.pdf", 1)]


def test_grading_rejects_out_of_range_marks():
    chunks = chunk_pages([
        {"source": "Local.pdf", "page_number": 3, "text": "Area = width × height", "document_id": "local"},
        {"source": "Other.pdf", "page_number": 1, "text": "Power = work / time", "document_id": "other"},
    ])
    index = DocumentIndex("fixture", chunks, [[1.0], [1.0]], "ollama")
    provider = SimpleNamespace(provider_name="ollama", embedding_model="fixture",
        embed=lambda _: [[1.0]], generate=lambda *_: {
            "status": "answer", "evidence_summary": "Area relation.",
            "claims": [{"text": "The dimensions were multiplied.", "source_ids": ["S1"]}],
            "marks": 8,
        })
    with pytest.raises(ProviderError, match="outside"):
        grade_answer(index, "What is area?", "Width times height", "One mark for the formula", 1, provider)


def test_formula_sheet_requires_source_equation_and_safe_typesetting():
    chunks = chunk_pages([
        {"source": "Lecture.pdf", "page_number": 3, "document_id": "local",
         "text": "Email = lecturer@example.com\nArea = width × height\nWorked example:\nArea = 12"},
    ])
    candidates = [
        {"name": "Rectangle area", "page": 3, "math": r"A=w\times h",
         "note": "w is width and h is height.", "quote": "Area = width × height"},
        {"name": "Worked value", "page": 3, "math": "A=12",
         "note": "The example.", "quote": "Area = 12"},
        {"name": "Contact", "page": 3, "math": "x=0",
         "note": "The lecturer.", "quote": "Email = lecturer@example.com"},
        {"name": "Invalid macro", "page": 3, "math": r"A=\input{test}",
         "note": "Should be rejected.", "quote": "Area = width × height"},
    ]
    provider = SimpleNamespace(generate=lambda *_: {"formulas": candidates})
    rows = formula_entries(SimpleNamespace(chunks=chunks), [{"id": "local"}], provider)
    assert [(row.name, row.source["page_number"]) for row in rows] == [("Rectangle area", 3)]
    assert not safe_math("A=^^5cinput{test}")
