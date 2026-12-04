import numpy as np
import pytest
from pydantic import ValidationError

from src.rag.embeddings import validate_embeddings
from src.rag.pdf_processor import chunk_pages, extract_pdf_pages
from src.reports import ReportArtifact


def test_pdf(tmp_path):
    pymupdf = pytest.importorskip("pymupdf")
    path = tmp_path / "test.pdf"
    with pymupdf.open() as document:
        document.new_page().insert_text((72, 72), "Economic research text.")
        document.new_page().insert_text((72, 72), "Second page.")
        document.save(path)
    pages = extract_pdf_pages(str(path))
    assert [p["page"] for p in pages] == [1, 2]
    assert "Economic" in pages[0]["text"]
    blank = tmp_path / "blank.pdf"
    with pymupdf.open() as document:
        document.new_page()
        document.save(blank)
    with pytest.raises(ValueError, match="OCR"):
        extract_pdf_pages(str(blank))
    with pytest.raises(FileNotFoundError):
        extract_pdf_pages(str(tmp_path / "missing.pdf"))


def test_chunking():
    chunks = chunk_pages([{"page": 3, "text": "a" * 100}], chunk_size=45, overlap=10)
    assert len(chunks) == 3
    assert all(c["page"] == 3 for c in chunks)
    assert len(chunks[-1]["content"]) == 30
    assert chunk_pages([]) == []
    for size, overlap in [(0, 0), (10, 10), (10, -1)]:
        with pytest.raises(ValueError):
            chunk_pages([], size, overlap)


def test_embedding_contract():
    assert validate_embeddings(np.ones((2, 384)), 2).shape == (2, 384)
    for vectors in [np.ones((2, 383)), np.full((2, 384), np.nan)]:
        with pytest.raises(ValueError):
            validate_embeddings(vectors, 2)


def test_report_structure_only():
    report = {
        "title": "Test",
        "executive_summary": "Summary",
        "findings": [{"statement": "Unverified claim", "evidence_ids": ["unknown"]}],
        "limitations": [],
    }
    assert ReportArtifact.model_validate({"report": report}).report.title == "Test"
    with pytest.raises(ValidationError):
        ReportArtifact.model_validate({"report": {"title": ""}})
