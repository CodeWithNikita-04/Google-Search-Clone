"""
src/vector_store.py
───────────────────
ChromaDB vector store interface: add, query, and manage document chunks.

Provides a thin, typed wrapper around LangChain's Chroma integration
so the rest of the application never imports chromadb or langchain_chroma
directly — all persistence concerns live here.

The store is persisted to disk at `settings.chroma_db_path` so
embeddings survive application restarts without re-processing PDFs.
"""

from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document

from src.config import settings
from src.embeddings import get_embedding_model
from src.logger import logger
from src.utils import timed


def _get_vector_store(collection_name: str | None = None) -> Chroma:
    """
    Instantiate (or open) the persistent ChromaDB vector store.

    ChromaDB will create the collection on first call and reopen it
    on subsequent calls using the persisted data on disk.

    Args:
        collection_name: Override the default collection name from settings.

    Returns:
        LangChain Chroma vector store instance.
    """
    embedding_model = get_embedding_model()
    resolved_collection = collection_name or settings.chroma_collection_name
    db_path = str(Path(settings.chroma_db_path).resolve())

    return Chroma(
        collection_name=resolved_collection,
        embedding_function=embedding_model,
        persist_directory=db_path,
    )


@timed
def add_documents(
    documents: list[Document],
    collection_name: str | None = None,
) -> int:
    """
    Embed and upsert a list of Documents into ChromaDB.

    Uses chunk_id from document metadata as the ChromaDB document ID
    so re-uploading the same PDF does not create duplicate entries.

    Args:
        documents: Chunk-level Documents from `text_chunker.chunk_documents`.
        collection_name: Optional collection name override.

    Returns:
        Number of documents successfully added.
    """
    if not documents:
        logger.warning("add_documents called with empty list — nothing to store")
        return 0

    store = _get_vector_store(collection_name)

    # Extract stable IDs from metadata for upsert behaviour
    ids = [doc.metadata.get("chunk_id", f"chunk_{i}") for i, doc in enumerate(documents)]

    store.add_documents(documents=documents, ids=ids)

    logger.info(f"Upserted {len(documents)} chunks into ChromaDB collection '{settings.chroma_collection_name}'")
    return len(documents)


@timed
def similarity_search(
    query: str,
    k: int | None = None,
    filter_source: str | None = None,
    collection_name: str | None = None,
) -> list[Document]:
    """
    Perform cosine similarity search over stored embeddings.

    Args:
        query: Natural language question string.
        k: Number of top results to return. Defaults to settings.top_k_results.
        filter_source: Optional filename to restrict search to one document.
        collection_name: Optional collection name override.

    Returns:
        List of the k most relevant Document chunks with their metadata.
    """
    store = _get_vector_store(collection_name)
    top_k = k or settings.top_k_results

    where_filter = None
    if filter_source:
        where_filter = {"source": {"$eq": filter_source}}

    try:
        results = store.similarity_search(
            query=query,
            k=top_k,
            filter=where_filter,
        )
    except Exception as exc:
        logger.error(f"ChromaDB similarity search failed: {exc}")
        raise

    logger.debug(f"Retrieved {len(results)} chunks for query: '{query[:60]}…'")
    return results


def get_collection_stats(collection_name: str | None = None) -> dict[str, int | list[str]]:
    """
    Return basic statistics about the current ChromaDB collection.

    Args:
        collection_name: Optional collection name override.

    Returns:
        Dictionary with 'total_chunks' and 'unique_sources' counts.
    """
    store = _get_vector_store(collection_name)

    try:
        collection = store._collection  # Access underlying chromadb collection
        count = collection.count()
        all_metadata = collection.get(include=["metadatas"])["metadatas"] or []
        unique_sources = sorted(
            {m.get("source", "unknown") for m in all_metadata if m}
        )
    except Exception as exc:
        logger.warning(f"Could not retrieve collection stats: {exc}")
        return {"total_chunks": 0, "unique_sources": []}

    return {
        "total_chunks": count,
        "unique_sources": unique_sources,
    }


def clear_collection(collection_name: str | None = None) -> None:
    """
    Delete all documents from the ChromaDB collection.

    Used by the UI's "Clear Knowledge Base" button.
    The collection itself is preserved (only its contents are removed).

    Args:
        collection_name: Optional collection name override.
    """
    store = _get_vector_store(collection_name)

    try:
        collection = store._collection
        all_ids = collection.get()["ids"]

        if all_ids:
            collection.delete(ids=all_ids)
            logger.info(f"Cleared {len(all_ids)} chunks from ChromaDB collection")
        else:
            logger.info("Collection was already empty — nothing to clear")

    except Exception as exc:
        logger.error(f"Failed to clear ChromaDB collection: {exc}")
        raise


def document_already_indexed(file_hash: str, collection_name: str | None = None) -> bool:
    """
    Check whether a document (identified by file hash) is already in the store.

    Prevents re-processing and re-embedding a PDF that has not changed,
    saving both computation time and storage.

    Args:
        file_hash: SHA-256 hash of the file to check.
        collection_name: Optional collection name override.

    Returns:
        True if at least one chunk with this file_hash exists in the store.
    """
    store = _get_vector_store(collection_name)

    try:
        collection = store._collection
        results = collection.get(
            where={"file_hash": {"$eq": file_hash}},
            limit=1,
        )
        return len(results.get("ids", [])) > 0
    except Exception as exc:
        logger.warning(f"Could not check document existence by hash: {exc}")
        return False
