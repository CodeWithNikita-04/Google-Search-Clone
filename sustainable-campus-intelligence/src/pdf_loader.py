"""
src/pdf_loader.py
─────────────────
PDF ingestion layer: loads one or more PDF files and extracts text
with per-page metadata using PyPDF.

Each loaded page is returned as a LangChain Document object carrying:
  - page_content  : extracted text string
  - metadata      : {"source": filename, "page": 0-indexed page number,
                     "total_pages": int, "file_hash": sha256 hex}

Design notes:
  - Skips blank/empty pages to avoid polluting the vector store.
  - Applies basic text cleaning to reduce whitespace noise.
  - Logs a warning (instead of raising) on individual page extraction
    failures so a single bad page does not abort the entire upload.
"""

from pathlib import Path
from typing import NamedTuple

from langchain_core.documents import Document
from pypdf import PdfReader

from src.logger import logger
from src.utils import clean_text, compute_file_hash, is_valid_pdf, sanitise_filename, timed


class LoadResult(NamedTuple):
    """Outcome of loading a single PDF file."""

    documents: list[Document]
    filename: str
    total_pages: int
    pages_loaded: int
    file_hash: str


@timed
def load_pdf(file_path: str | Path) -> LoadResult:
    """
    Extract text from a single PDF file, one Document per page.

    Args:
        file_path: Path to the PDF on disk.

    Returns:
        LoadResult containing the list of Documents and summary statistics.

    Raises:
        ValueError: If the file is not a valid PDF.
        FileNotFoundError: If the file does not exist.
    """
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {path}")

    if not is_valid_pdf(path):
        raise ValueError(f"File does not appear to be a valid PDF: {path.name}")

    filename = sanitise_filename(path.name)
    file_hash = compute_file_hash(path)

    logger.info(f"Loading PDF: {filename}")

    try:
        reader = PdfReader(str(path))
    except Exception as exc:
        raise ValueError(f"Could not open PDF '{filename}': {exc}") from exc

    total_pages = len(reader.pages)
    documents: list[Document] = []

    for page_num, page in enumerate(reader.pages):
        try:
            raw_text = page.extract_text() or ""
            text = clean_text(raw_text)

            # Skip pages that yield no readable content
            if len(text.strip()) < 20:
                logger.debug(f"Skipping blank/near-blank page {page_num + 1} in {filename}")
                continue

            doc = Document(
                page_content=text,
                metadata={
                    "source": filename,
                    "page": page_num,           # 0-indexed; display as page_num+1
                    "total_pages": total_pages,
                    "file_hash": file_hash,
                },
            )
            documents.append(doc)

        except Exception as exc:
            # Log and continue — don't abort for a single bad page
            logger.warning(f"Failed to extract page {page_num + 1} from {filename}: {exc}")
            continue

    pages_loaded = len(documents)
    logger.info(f"Loaded {pages_loaded}/{total_pages} pages from '{filename}'")

    return LoadResult(
        documents=documents,
        filename=filename,
        total_pages=total_pages,
        pages_loaded=pages_loaded,
        file_hash=file_hash,
    )


@timed
def load_pdfs(file_paths: list[str | Path]) -> list[Document]:
    """
    Load and extract text from multiple PDF files.

    Failures on individual files are logged and skipped so a single
    corrupt file does not prevent the rest from being processed.

    Args:
        file_paths: List of paths to PDF files.

    Returns:
        Flat list of Document objects from all successfully loaded PDFs.
    """
    all_documents: list[Document] = []

    for file_path in file_paths:
        try:
            result = load_pdf(file_path)
            all_documents.extend(result.documents)
        except (FileNotFoundError, ValueError) as exc:
            logger.error(f"Skipping file due to error: {exc}")
            continue

    logger.info(f"Total documents loaded across all PDFs: {len(all_documents)}")
    return all_documents


def save_uploaded_file(uploaded_file: object, upload_dir: str | Path) -> Path:
    """
    Persist a Streamlit UploadedFile object to disk.

    Streamlit's UploadedFile is a file-like object with a `.name`
    attribute and `.read()` method. We write it to the configured
    upload directory so the rest of the pipeline can access it by path.

    Args:
        uploaded_file: Streamlit UploadedFile object.
        upload_dir: Target directory for saved files.

    Returns:
        Path to the saved file on disk.
    """
    upload_path = Path(upload_dir)
    upload_path.mkdir(parents=True, exist_ok=True)

    safe_name = sanitise_filename(uploaded_file.name)  # type: ignore[attr-defined]
    destination = upload_path / safe_name

    with open(destination, "wb") as f:
        f.write(uploaded_file.read())  # type: ignore[attr-defined]

    logger.debug(f"Saved uploaded file to: {destination}")
    return destination
