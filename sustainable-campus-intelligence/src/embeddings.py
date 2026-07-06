"""
src/embeddings.py
─────────────────
Embedding model wrapper using HuggingFace sentence-transformers.

Runs entirely locally — no API call, no cost, no rate limit.
The default model `all-MiniLM-L6-v2` is a strong 384-dimensional
model optimised for semantic similarity tasks and runs comfortably
on CPU.

The class wraps LangChain's HuggingFaceEmbeddings so it can be
passed directly to any LangChain vector store or retriever.
"""

from functools import lru_cache

from langchain_community.embeddings import HuggingFaceEmbeddings

from src.config import settings
from src.logger import logger


@lru_cache(maxsize=1)
def get_embedding_model(model_name: str | None = None) -> HuggingFaceEmbeddings:
    """
    Return a cached HuggingFaceEmbeddings instance.

    Uses @lru_cache so the model is loaded from disk exactly once per
    process lifetime regardless of how many times this function is called —
    model loading is expensive (~1-2 seconds) and should not repeat.

    Args:
        model_name: HuggingFace model identifier. Defaults to the value
                    in settings if not provided. Must be hashable for lru_cache.

    Returns:
        Configured HuggingFaceEmbeddings instance.
    """
    resolved_name = model_name or settings.embedding_model_name

    logger.info(f"Loading embedding model: {resolved_name}")

    model_kwargs = {"device": "cpu"}   # Switch to "cuda" if GPU is available
    encode_kwargs = {
        "normalize_embeddings": True,  # Cosine similarity becomes dot product
        "batch_size": 32,
    }

    embeddings = HuggingFaceEmbeddings(
        model_name=resolved_name,
        model_kwargs=model_kwargs,
        encode_kwargs=encode_kwargs,
    )

    logger.info(f"Embedding model '{resolved_name}' ready")
    return embeddings


def embed_texts(texts: list[str]) -> list[list[float]]:
    """
    Embed a list of text strings into dense vectors.

    Convenience wrapper that fetches the singleton model and calls
    embed_documents. Useful for one-off embedding tasks outside of
    LangChain's chain abstractions.

    Args:
        texts: List of strings to embed.

    Returns:
        List of embedding vectors (list of floats).
    """
    if not texts:
        logger.warning("embed_texts called with empty list")
        return []

    model = get_embedding_model()
    vectors = model.embed_documents(texts)
    logger.debug(f"Embedded {len(texts)} texts → {len(vectors[0])}-dim vectors")
    return vectors


def embed_query(query: str) -> list[float]:
    """
    Embed a single query string for similarity search.

    Uses embed_query (vs embed_documents) which may apply query-specific
    pre-processing in asymmetric embedding models.

    Args:
        query: Natural language question string.

    Returns:
        Single embedding vector as a list of floats.
    """
    model = get_embedding_model()
    return model.embed_query(query)
