from pathlib import Path

import pymupdf


def extract_pdf_pages(pdf_path: str):
    if not Path(pdf_path).is_file():
        raise FileNotFoundError(pdf_path)
    pages = []

    with pymupdf.open(pdf_path) as document:
        if document.needs_pass:
            raise ValueError("Password-protected PDF is not supported")
        for page_number, page in enumerate(document, start=1):
            text = page.get_text("text").strip()

            if not text:
                continue

            pages.append(
                {
                    "page": page_number,
                    "text": text,
                }
            )

    if not pages:
        raise ValueError("No extractable text; scanned PDFs require OCR (not implemented)")
    return pages


def chunk_pages(pages, chunk_size=900, overlap=150):
    """Split page text into overlapping chunks."""

    if overlap < 0 or chunk_size <= overlap:
        raise ValueError("Invalid chunk settings")

    chunks = []
    step = chunk_size - overlap

    for page in pages:
        text = " ".join(page["text"].split())

        for start in range(0, len(text), step):
            chunk = text[start : start + chunk_size]

            if not chunk:
                continue

            chunks.append(
                {
                    "page": page["page"],
                    "content": chunk,
                }
            )

    return chunks


if __name__ == "__main__":
    pdf = Path(__file__).resolve().parents[2] / "data/documents/sample_report.pdf"

    pages = extract_pdf_pages(str(pdf))
    chunks = chunk_pages(pages)

    print("Pages extracted:", len(pages))
    print("Chunks created:", len(chunks))

    if chunks:
        print("\nFirst chunk:")
        print(chunks[0])
