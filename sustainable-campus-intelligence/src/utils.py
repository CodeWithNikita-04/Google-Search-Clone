"""
src/utils.py
────────────
Reusable utility functions shared across the pipeline.

Covers: file validation, text sanitisation, metadata formatting,
timing decorators, and display helpers.
"""

import hashlib
import time
from functools import wraps
from pathlib import Path
from typing import Any, Callable, TypeVar

from src.logger import logger

F = TypeVar("F", bound=Callable[..., Any])


# ── File Utilities ────────────────────────────────────────────────────────────


def is_valid_pdf(file_path: str | Path) -> bool:
    """
    Check whether a file is a valid PDF by inspecting its magic bytes.

    Args:
        file_path: Path to the file.

    Returns:
        True if the file begins with the PDF magic bytes %PDF.
    """
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        return False
    try:
        with open(path, "rb") as f:
            header = f.read(4)
        return header == b"%PDF"
    except OSError as e:
        logger.warning(f"Could not read file header for {path}: {e}")
        return False


def compute_file_hash(file_path: str | Path) -> str:
    """
    Compute the SHA-256 hash of a file for deduplication.

    Args:
        file_path: Path to the file.

    Returns:
        Hex-encoded SHA-256 digest string.
    """
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def sanitise_filename(filename: str) -> str:
    """
    Strip path traversal characters and normalise a filename.

    Args:
        filename: Raw filename from upload.

    Returns:
        Safe filename string.
    """
    return Path(filename).name.replace("..", "").strip()


def get_file_size_mb(file_path: str | Path) -> float:
    """
    Return the size of a file in megabytes.

    Args:
        file_path: Path to the file.

    Returns:
        File size in MB rounded to 2 decimal places.
    """
    return round(Path(file_path).stat().st_size / (1024 * 1024), 2)


# ── Text Utilities ────────────────────────────────────────────────────────────


def truncate_text(text: str, max_chars: int = 300, suffix: str = "…") -> str:
    """
    Truncate text to a maximum character length with a trailing ellipsis.

    Args:
        text: Source text.
        max_chars: Maximum characters before truncation.
        suffix: String appended when truncation occurs.

    Returns:
        Possibly-truncated string.
    """
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + suffix


def clean_text(text: str) -> str:
    """
    Remove excessive whitespace and normalise line endings.

    Args:
        text: Raw extracted text.

    Returns:
        Cleaned text string.
    """
    import re

    # Collapse multiple whitespace/newlines into a single space
    text = re.sub(r"\s+", " ", text)
    # Restore paragraph breaks at sentence boundaries (heuristic)
    text = re.sub(r"\. ([A-Z])", r".\n\1", text)
    return text.strip()


# ── Metadata Utilities ────────────────────────────────────────────────────────


def format_source_metadata(metadata: dict[str, Any]) -> str:
    """
    Format a chunk's metadata dictionary into a human-readable citation string.

    Args:
        metadata: Dictionary containing 'source', 'page', 'chunk_index' etc.

    Returns:
        Citation string such as "annual_report.pdf — Page 4, Chunk 2"
    """
    source = metadata.get("source", "Unknown document")
    page = metadata.get("page", None)
    chunk_index = metadata.get("chunk_index", None)

    parts = [source]
    if page is not None:
        parts.append(f"Page {page + 1}")  # Convert 0-indexed to 1-indexed
    if chunk_index is not None:
        parts.append(f"Chunk {chunk_index + 1}")

    return " — ".join(parts)


def build_document_id(source: str, page: int, chunk_index: int) -> str:
    """
    Build a stable, unique ID for a document chunk.

    Combines source filename, page number, and chunk index to produce
    a deterministic hash-based identifier for ChromaDB.

    Args:
        source: Source filename.
        page: 0-indexed page number.
        chunk_index: 0-indexed chunk position within the page.

    Returns:
        Hex-encoded SHA-256 prefix (16 chars) suitable for use as a DB ID.
    """
    raw = f"{source}::{page}::{chunk_index}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


# ── Performance Utilities ─────────────────────────────────────────────────────


def timed(func: F) -> F:
    """
    Decorator that logs the execution time of a function.

    Usage:
        @timed
        def my_function(): ...
    """

    @wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        logger.debug(f"{func.__qualname__} completed in {elapsed:.3f}s")
        return result

    return wrapper  # type: ignore[return-value]


# ── Display Utilities ─────────────────────────────────────────────────────────


def format_chunk_preview(text: str, max_chars: int = 250) -> str:
    """
    Format a chunk's text for display in the source card UI.

    Strips leading/trailing whitespace and truncates for readability.

    Args:
        text: Raw chunk text.
        max_chars: Maximum display characters.

    Returns:
        Formatted preview string.
    """
    cleaned = " ".join(text.split())
    return truncate_text(cleaned, max_chars)


def count_tokens_approx(text: str) -> int:
    """
    Approximate token count using the common heuristic of 4 chars per token.

    This avoids importing tiktoken for a rough estimate used only in logging.

    Args:
        text: Input text.

    Returns:
        Estimated token count.
    """
    return len(text) // 4
