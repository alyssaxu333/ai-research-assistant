"""
Document chunking - splits documents into smaller pieces for vector search.

Why chunk? Two reasons:
1. Embedding models work better on focused text (a paragraph, not a book)
2. Smaller chunks mean more precise retrieval - you get the relevant
   paragraph, not the whole page

We implement two strategies:
- Fixed-size: simple, predictable, good baseline
- Semantic: smarter, splits at natural boundaries (headings, paragraphs)
"""

import re


def chunk_fixed_size(
    text: str,
    chunk_size: int = 500,
    overlap: int = 100,
) -> list[str]:
    """
    Split text into fixed-size chunks with overlap.

    This is the simplest strategy. It splits every `chunk_size` characters,
    with `overlap` characters repeated between consecutive chunks.

    Overlap is important because information at chunk boundaries would
    otherwise be split across two chunks and hard to retrieve.

    Example with chunk_size=10, overlap=3:
        "Hello world, how are you doing today"
        -> ["Hello worl", "orld, how ", "how are yo", "re you doi", "doing toda", "today"]

    Args:
        text: The document text to chunk.
        chunk_size: Maximum characters per chunk.
        overlap: Characters to repeat between chunks.

    Returns:
        List of text chunks.
    """
    if not text.strip():
        return []

    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        # Move forward by (chunk_size - overlap) so the next chunk
        # starts `overlap` characters before the previous chunk ended
        start += chunk_size - overlap

    return chunks


def chunk_semantic(text: str, max_chunk_size: int = 1000) -> list[str]:
    """
    Split text at natural boundaries: headings and double newlines.

    This produces more meaningful chunks because each chunk is a
    self-contained section rather than an arbitrary slice of text.

    Strategy:
    1. Split on markdown headings (## or ###) and double newlines
    2. If a section is still too large, fall back to fixed-size chunking
    3. If a section is very small, merge it with the next one

    Args:
        text: The document text to chunk.
        max_chunk_size: Maximum characters per chunk. Sections larger
            than this get split with fixed-size chunking.

    Returns:
        List of text chunks.
    """
    if not text.strip():
        return []

    # Split on markdown headings or double newlines.
    # re.split keeps the delimiter when we use a capture group (...).
    # So "## Heading\ntext" splits into ["## Heading", "\n", "text"].
    parts = re.split(r"(^#{1,3}\s+.+$)", text, flags=re.MULTILINE)

    # Reassemble: attach each heading to the text that follows it
    sections = []
    current = ""
    for part in parts:
        # If this part is a heading and we have accumulated text, save it
        if re.match(r"^#{1,3}\s+", part) and current.strip():
            sections.append(current.strip())
            current = part
        else:
            current += part

    if current.strip():
        sections.append(current.strip())

    # Further split on double newlines within each section
    finer_sections = []
    for section in sections:
        paragraphs = section.split("\n\n")
        finer_sections.extend([p.strip() for p in paragraphs if p.strip()])

    # Merge small sections and split large ones
    chunks = []
    buffer = ""

    for section in finer_sections:
        # If adding this section would exceed max size, save the buffer
        if buffer and len(buffer) + len(section) + 1 > max_chunk_size:
            chunks.append(buffer)
            buffer = section
        else:
            buffer = f"{buffer}\n{section}".strip() if buffer else section

    if buffer:
        chunks.append(buffer)

    # Split any chunks that are still too large
    final_chunks = []
    for chunk in chunks:
        if len(chunk) > max_chunk_size:
            final_chunks.extend(chunk_fixed_size(chunk, max_chunk_size, overlap=100))
        else:
            final_chunks.append(chunk)

    return final_chunks


def chunk_document(
    document: dict,
    strategy: str = "semantic",
    **kwargs,
) -> list[dict]:
    """
    Chunk a document and preserve its source metadata.

    Takes a document dict from the loader and returns a list of chunk dicts,
    each with the text and source info for citations.

    Args:
        document: Dict with "content" and "source" keys (from loader).
        strategy: "fixed" for fixed-size or "semantic" for semantic chunking.
        **kwargs: Passed to the chunking function (chunk_size, overlap, etc.).

    Returns:
        List of chunk dicts with "text", "source", and "chunk_index" keys.
    """
    text = document["content"]
    source = document["source"]

    if strategy == "fixed":
        texts = chunk_fixed_size(text, **kwargs)
    else:
        texts = chunk_semantic(text, **kwargs)

    return [
        {
            "text": chunk_text,
            "source": source,
            "chunk_index": i,
        }
        for i, chunk_text in enumerate(texts)
    ]
