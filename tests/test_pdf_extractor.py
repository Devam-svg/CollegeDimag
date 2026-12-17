import pymupdf
import pytest

from collegedimag.pdf_extractor import extract_pdf_pages


def test_extract_pdf_pages_preserves_text_and_metadata(tmp_path):
    pdf_path = tmp_path / "sample.pdf"

    with pymupdf.open() as document:
        first_page = document.new_page()
        first_page.insert_text((72, 72), "Support Vector Machines")

        second_page = document.new_page()
        second_page.insert_text((72, 72), "Maximum margin classifier")

        document.new_page()  # A deliberately blank third page.
        document.save(pdf_path)

    records = extract_pdf_pages(pdf_path)

    assert len(records) == 3
    assert [record["page_number"] for record in records] == [1, 2, 3]
    assert all(record["source"] == "sample.pdf" for record in records)

    assert records[0]["text"] == "Support Vector Machines"
    assert records[1]["text"] == "Maximum margin classifier"
    assert records[2]["text"] == ""

def test_extract_pdf_pages_rejects_missing_file(tmp_path):
    missing_path = tmp_path / "does_not_exist.pdf"

    with pytest.raises(FileNotFoundError):
        extract_pdf_pages(missing_path)