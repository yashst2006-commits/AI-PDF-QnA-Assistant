from pypdf import PdfReader


def extract_pages(pdf_docs):
    """Extract text while preserving each PDF's page number."""
    pages = []

    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)

        for page_number, page in enumerate(pdf_reader.pages, start=1):
            page_text = page.extract_text() or ""
            pages.append(
                {
                    "text": page_text,
                    "page": page_number,
                }
            )

    return pages


def extract_text(pdf_docs):
    """Extract raw text from PDFs (kept for backward compatibility)."""
    pages = extract_pages(pdf_docs)
    return "".join(f"{page['text']}\n" for page in pages if page["text"])


def split_text(text, chunk_size=1000):
    """Split raw text into chunks (kept for backward compatibility)."""
    return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]


def split_pages(pages, chunk_size=1000):
    """Split page-aware text while retaining its source page."""
    chunks = []

    for page in pages:
        page_text = page["text"]

        for i in range(0, len(page_text), chunk_size):
            chunk_text = page_text[i : i + chunk_size]

            if chunk_text.strip():
                chunks.append(
                    {
                        "text": chunk_text,
                        "page": page["page"],
                    }
                )

    return chunks
