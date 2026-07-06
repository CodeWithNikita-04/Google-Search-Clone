"""
src/retriever.py
────────────────
Semantic retrieval layer: given a natural language query, returns the
most relevant document chunks and their formatted source citations.

Sits between the vector store and the RAG pipeline. Handles:
  - Query embedding and similarity search delegation to vector_store
  - Deduplication of identical chunks (can appear if the same document
    was uploaded more than once with different filenames)
  - Structuring retrieval results into a typed RetrievalResult object
    consumed by rag_pipeline and the Streamlit UI

Also exposes a LangChain Retriever-compatible object via
`get_langchain_retriever()` for use inside LangChain chains.
"""

from dataclasses import dataclass, field

from langchain_chroma import Chroma
from langchain_core.documents import Document

from src.config import settings
from src.embeddings import get_embedding_model
from src.logger import logger
from src.utils import format_chunk_preview, format_source_metadata, timed
from src.vector_store import similarity_search


@dataclass
class SourceReference:
    """A single retrieved chunk with human-readable citation fields."""

    document_name: str
    page_number: int          # 1-indexed for display
    chunk_index: int          # 1-indexed for display
    content_preview: str      # Truncated text for the source card UI
    full_content: str         # Complete chunk text sent to LLM
    citation_label: str       # e.g. "annual_report.pdf — Page 3, Chunk 1"
    relevance_score: float = 1.0


@dataclass
class RetrievalResult:
    """Output of a single retrieval operation."""

    query: str
    sources: list[SourceReference] = field(default_factory=list)
    context_text: str = ""    # Concatenated chunk texts for LLM prompt

    @property
    def has_results(self) -> bool:
        return len(self.sources) > 0

    @property
    def unique_documents(self) -> list[str]:
        return sorted({s.document_name for s in self.sources})


def _deduplicate_chunks(documents: list[Document]) -> list[Document]:
    """
    Remove duplicate chunks based on their chunk_id metadata field.

    Preserves insertion order (first occurrence wins).

    Args:
        documents: Raw list of retrieved Documents, possibly with duplicates.

    Returns:
        Deduplicated list of Documents.
    """
    seen_ids: set[str] = set()
    unique: list[Document] = []

    for doc in documents:
        chunk_id = doc.metadata.get("chunk_id", doc.page_content[:64])
        if chunk_id not in seen_ids:
            seen_ids.add(chunk_id)
            unique.append(doc)

    removed = len(documents) - len(unique)
    if removed > 0:
        logger.debug(f"Deduplication removed {removed} duplicate chunk(s)")

    return unique


def _document_to_source_reference(doc: Document) -> SourceReference:
    """
    Convert a LangChain Document into a typed SourceReference.

    Args:
        doc: Retrieved Document chunk with metadata.

    Returns:
        Populated SourceReference dataclass instance.
    """
    metadata = doc.metadata
    source = metadata.get("source", "Unknown document")
    page_0idx = metadata.get("page", 0)
    chunk_0idx = metadata.get("chunk_index", 0)

    return SourceReference(
        document_name=source,
        page_number=page_0idx + 1,     # Convert to 1-indexed
        chunk_index=chunk_0idx + 1,    # Convert to 1-indexed
        content_preview=format_chunk_preview(doc.page_content),
        full_content=doc.page_content,
        citation_label=format_source_metadata(metadata),
    )


@timed
def retrieve(
    query: str,
    k: int | None = None,
    filter_source: str | None = None,
) -> RetrievalResult:
    """
    Retrieve the most semantically relevant document chunks for a query.

    Steps:
      1. Embed the query using the configured embedding model.
      2. Run cosine similarity search against ChromaDB.
      3. Deduplicate results.
      4. Convert each Document to a SourceReference.
      5. Concatenate chunk texts into a single context string for the LLM.

    Args:
        query: Natural language question from the user.
        k: Number of top chunks to retrieve (default from settings).
        filter_source: Optional filename to search within a single document.

    Returns:
        RetrievalResult with source references and concatenated context.
    """
    if not query.strip():
        logger.warning("retrieve() called with empty query")
        return RetrievalResult(query=query)

    top_k = k or settings.top_k_results

    raw_docs = similarity_search(query=query, k=top_k, filter_source=filter_source)

    if not raw_docs:
        logger.info(f"No chunks retrieved for query: '{query[:60]}…'")
        return RetrievalResult(query=query)

    unique_docs = _deduplicate_chunks(raw_docs)
    sources = [_document_to_source_reference(doc) for doc in unique_docs]

    # Build the context string — labelled sections make the LLM's job easier
    context_parts = []
    for i, source in enumerate(sources, start=1):
        header = f"[Source {i}: {source.citation_label}]"
        context_parts.append(f"{header}\n{source.full_content}")

    context_text = "\n\n---\n\n".join(context_parts)

    logger.info(
        f"Retrieved {len(sources)} chunks from "
        f"{len({s.document_name for s in sources})} document(s)"
    )

    return RetrievalResult(
        query=query,
        sources=sources,
        context_text=context_text,
    )


def get_langchain_retriever(
    k: int | None = None,
    collection_name: str | None = None,
) -> object:
    """
    Return a LangChain BaseRetriever instance for use inside LCEL chains.

    This is the integration point if you want to use LangChain's chain
    abstractions (e.g. RetrievalQA, ConversationalRetrievalChain) instead
    of calling `retrieve()` directly.

    Args:
        k: Number of documents to retrieve.
        collection_name: ChromaDB collection override.

    Returns:
        A LangChain VectorStoreRetriever instance.
    """
    from pathlib import Path

    resolved_collection = collection_name or settings.chroma_collection_name
    db_path = str(Path(settings.chroma_db_path).resolve())
    embedding_model = get_embedding_model()

    store = Chroma(
        collection_name=resolved_collection,
        embedding_function=embedding_model,
        persist_directory=db_path,
    )

    return store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k or settings.top_k_results},
    )
