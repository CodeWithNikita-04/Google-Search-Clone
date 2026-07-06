"""
src/text_chunker.py
───────────────────
Splits extracted Document pages into smaller, overlapping chunks
suitable for embedding and retrieval.

Strategy: RecursiveCharacterTextSplitter from LangChain.
  - Tries to split on paragraphs (\\n\\n), then newlines (\\n),
    then sentences (". "), then word boundaries (" "), and finally
    individual characters as a last resort.
  - Overlap preserves context across chunk boundaries so questions
    that span two chunks are still answerable.

Chunk metadata is enriched with a unique `chunk_index` per source
document so the UI can display "Page 3, Chunk 2" citations.
"""

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import settings
from src.logger import logger
from src.utils import build_document_id, timed


def _build_splitter(
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> RecursiveCharacterTextSplitter:
    """
    Instantiate a RecursiveCharacterTextSplitter with the given parameters.

    Falls back to values from `settings` when not explicitly provided,
    which allows callers to override defaults in tests.

    Args:
        chunk_size: Characters per chunk (default from settings).
        chunk_overlap: Overlap between chunks (default from settings).

    Returns:
        Configured RecursiveCharacterTextSplitter instance.
    """
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size or settings.chunk_size,
        chunk_overlap=chunk_overlap or settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
        is_separator_regex=False,
    )


@timed
def chunk_documents(
    documents: list[Document],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[Document]:
    """
    Split a list of page-level Documents into smaller, overlapping chunks.

    For each chunk produced:
      - Inherits all metadata from its parent page Document.
      - Receives an additional `chunk_index` counter (0-based) scoped
        per (source, page) pair.
      - Receives a stable `chunk_id` hash for ChromaDB deduplication.

    Args:
        documents: Page-level Documents from `pdf_loader.load_pdfs`.
        chunk_size: Override chunk size in characters.
        chunk_overlap: Override overlap in characters.

    Returns:
        List of chunk-level Document objects ready for embedding.
    """
    if not documents:
        logger.warning("chunk_documents called with an empty document list")
        return []

    splitter = _build_splitter(chunk_size, chunk_overlap)
    raw_chunks = splitter.split_documents(documents)

    # Assign per-(source, page) chunk indices and stable IDs
    # We track a counter per (source, page) tuple so numbering resets for each page
    index_tracker: dict[tuple[str, int], int] = {}
    enriched_chunks: list[Document] = []

    for chunk in raw_chunks:
        source: str = chunk.metadata.get("source", "unknown")
        page: int = chunk.metadata.get("page", 0)

        key = (source, page)
        chunk_index = index_tracker.get(key, 0)
        index_tracker[key] = chunk_index + 1

        chunk_id = build_document_id(source, page, chunk_index)

        enriched_chunk = Document(
            page_content=chunk.page_content,
            metadata={
                **chunk.metadata,
                "chunk_index": chunk_index,
                "chunk_id": chunk_id,
            },
        )
        enriched_chunks.append(enriched_chunk)

    total_input_pages = len(documents)
    total_chunks = len(enriched_chunks)
    avg_per_page = total_chunks / total_input_pages if total_input_pages > 0 else 0

    logger.info(
        f"Chunked {total_input_pages} pages → {total_chunks} chunks "
        f"(avg {avg_per_page:.1f} chunks/page)"
    )

    return enriched_chunks


def get_chunk_statistics(chunks: list[Document]) -> dict[str, float | int]:
    """
    Compute descriptive statistics over a list of chunks.

    Useful for debugging chunking configuration and understanding
    how much content was extracted from uploaded documents.

    Args:
        chunks: List of chunk Documents.

    Returns:
        Dictionary with count, min/max/mean character length statistics.
    """
    if not chunks:
        return {"count": 0, "min_len": 0, "max_len": 0, "mean_len": 0.0}

    lengths = [len(c.page_content) for c in chunks]
    return {
        "count": len(chunks),
        "min_len": min(lengths),
        "max_len": max(lengths),
        "mean_len": round(sum(lengths) / len(lengths), 1),
    }
