import pdfplumber

def parse_pdf(file_bytes: bytes) -> list[dict]:
    """Extract text from PDF bytes, returning structured pages."""
    pages = []
    with pdfplumber.open(file_bytes) as pdf:
        for i, page in enumerate(pdf.pages):
            text = page.extract_text() or ""
            pages.append({"page_num": i + 1, "text": text})
    return pages

def pages_to_full_text(pages: list[dict]) -> str:
    """Return full text from pages"""
    return "\n\n".join(p["text"] for p in pages if p["text"])