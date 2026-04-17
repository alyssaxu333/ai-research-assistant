"""
Document loader - reads files from a directory into a standard format.

This is the first step in a RAG pipeline: get documents into the system.
We support markdown (.md) and PDF (.pdf) files.

Each document becomes a dict with:
- "content": the text content
- "source": the file path (so we can cite it later)
"""

from pathlib import Path

import fitz  # PyMuPDF - the library is called "fitz" for historical reasons


def load_markdown(file_path: Path) -> dict:
    """
    Load a markdown file and return it as a document dict.

    Args:
        file_path: Path to the .md file.

    Returns:
        Dict with "content" (the text) and "source" (the file name).
    """
    text = file_path.read_text(encoding="utf-8")
    return {
        "content": text,
        "source": file_path.name,
    }


def load_pdf(file_path: Path) -> dict:
    """
    Load a PDF file and return it as a document dict.

    Uses PyMuPDF to extract text from every page of the PDF.

    Args:
        file_path: Path to the .pdf file.

    Returns:
        Dict with "content" (all pages concatenated) and "source" (the file name).
    """
    doc = fitz.open(file_path)
    # Extract text from each page and join them with newlines
    pages = [page.get_text() for page in doc]
    text = "\n".join(pages)
    doc.close()
    return {
        "content": text,
        "source": file_path.name,
    }


def load_documents(docs_dir: str = "docs") -> list[dict]:
    """
    Load all supported documents from a directory.

    Scans the directory for .md and .pdf files and loads each one.

    Args:
        docs_dir: Path to the directory containing documents.

    Returns:
        List of document dicts, each with "content" and "source" keys.

    Raises:
        FileNotFoundError: If the docs directory doesn't exist.
    """
    docs_path = Path(docs_dir)
    if not docs_path.exists():
        raise FileNotFoundError(f"Documents directory not found: {docs_dir}")

    documents = []

    # Mapping of file extension to its loader function
    loaders = {
        ".md": load_markdown,
        ".pdf": load_pdf,
    }

    # sorted() so we always process files in the same order
    for file_path in sorted(docs_path.iterdir()):
        loader = loaders.get(file_path.suffix.lower())
        if loader:
            doc = loader(file_path)
            documents.append(doc)

    return documents
