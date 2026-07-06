"""
src/rag_pipeline.py
───────────────────
End-to-end RAG (Retrieval-Augmented Generation) pipeline.

Orchestrates the complete question-answering flow:
  1. Retrieve relevant chunks from ChromaDB using semantic similarity.
  2. Build a grounded prompt from the retrieved context.
  3. Call the OpenAI-compatible LLM for answer generation.
  4. Return a structured PipelineResult with the answer and source citations.

The pipeline is intentionally stateless — each call is independent.
Session state is managed at the Streamlit layer (app.py), not here.

Error handling strategy:
  - Retrieval failure → raise (no results = no valid answer possible)
  - LLM failure → raise with descriptive message (caller shows error to user)
  - Empty knowledge base → return graceful "please upload documents" response
"""

from dataclasses import dataclass, field

from langchain_openai import ChatOpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

from src.config import settings
from src.logger import logger
from src.prompts import get_no_context_prompt, get_rag_prompt
from src.retriever import RetrievalResult, SourceReference, retrieve
from src.utils import count_tokens_approx, timed
from src.vector_store import get_collection_stats


@dataclass
class PipelineResult:
    """
    Structured output of a single RAG pipeline invocation.

    Returned to the Streamlit UI layer so it can render the answer
    and source citation cards without reaching back into the pipeline.
    """

    question: str
    answer: str
    sources: list[SourceReference] = field(default_factory=list)
    retrieval_result: RetrievalResult | None = None
    model_used: str = ""
    approximate_tokens_used: int = 0
    error: str | None = None

    @property
    def has_sources(self) -> bool:
        return len(self.sources) > 0

    @property
    def is_error(self) -> bool:
        return self.error is not None


def _build_llm() -> ChatOpenAI:
    """
    Instantiate the LangChain ChatOpenAI client from settings.

    Returns:
        Configured ChatOpenAI instance.
    """
    return ChatOpenAI(
        model=settings.model_name,
        temperature=settings.temperature,
        max_tokens=settings.max_tokens,
        api_key=settings.openai_api_key,
        timeout=60,
        max_retries=2,
    )


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    reraise=True,
)
def _call_llm(llm: ChatOpenAI, prompt_value: object) -> str:
    """
    Call the LLM with exponential-backoff retry on transient failures.

    Retries up to 3 times on any exception, waiting 2→4→8 seconds
    between attempts to handle rate limits and temporary API errors.

    Args:
        llm: Configured ChatOpenAI instance.
        prompt_value: Formatted prompt ready for the model.

    Returns:
        Generated answer string.

    Raises:
        Exception: Re-raised after 3 failed attempts.
    """
    response = llm.invoke(prompt_value)
    return response.content  # type: ignore[return-value]


def _is_knowledge_base_empty() -> bool:
    """
    Check whether the ChromaDB collection has any indexed documents.

    Returns:
        True if the collection contains zero chunks.
    """
    stats = get_collection_stats()
    return stats["total_chunks"] == 0


@timed
def run_rag_pipeline(
    question: str,
    k: int | None = None,
    filter_source: str | None = None,
) -> PipelineResult:
    """
    Execute the full RAG pipeline for a user question.

    Args:
        question: Natural language question from the user.
        k: Number of chunks to retrieve (defaults to settings.top_k_results).
        filter_source: Optional filename to search within a single document.

    Returns:
        PipelineResult containing the generated answer and source references.
    """
    question = question.strip()

    if not question:
        return PipelineResult(
            question=question,
            answer="Please enter a question.",
            error="Empty question",
        )

    logger.info(f"RAG pipeline invoked — question: '{question[:80]}…'")

    # ── Guard: Empty knowledge base ───────────────────────────────────────────
    if _is_knowledge_base_empty():
        logger.info("Knowledge base is empty — returning guidance response")
        llm = _build_llm()
        no_context_prompt = get_no_context_prompt()
        formatted = no_context_prompt.format_messages(question=question)
        try:
            answer = _call_llm(llm, formatted)
        except Exception as exc:
            answer = (
                "No documents are currently loaded. "
                "Please upload sustainability PDF documents using the sidebar to get started."
            )
            logger.warning(f"LLM call failed on empty KB response: {exc}")

        return PipelineResult(
            question=question,
            answer=answer,
            model_used=settings.model_name,
        )

    # ── Step 1: Retrieve relevant chunks ──────────────────────────────────────
    try:
        retrieval_result = retrieve(query=question, k=k, filter_source=filter_source)
    except Exception as exc:
        logger.error(f"Retrieval failed: {exc}")
        return PipelineResult(
            question=question,
            answer="An error occurred while searching the knowledge base.",
            error=str(exc),
        )

    # ── Step 2: Build the grounded prompt ─────────────────────────────────────
    rag_prompt = get_rag_prompt()

    if retrieval_result.has_results:
        context = retrieval_result.context_text
    else:
        # Retrieval returned nothing — LLM should acknowledge the gap
        context = (
            "No relevant passages were found in the uploaded documents "
            "for this specific question."
        )

    formatted_prompt = rag_prompt.format_messages(
        context=context,
        question=question,
    )

    # ── Step 3: Generate answer ────────────────────────────────────────────────
    llm = _build_llm()

    try:
        answer = _call_llm(llm, formatted_prompt)
    except Exception as exc:
        logger.error(f"LLM generation failed: {exc}")
        return PipelineResult(
            question=question,
            answer="Answer generation failed. Please check your API key and try again.",
            sources=retrieval_result.sources,
            retrieval_result=retrieval_result,
            error=str(exc),
        )

    # ── Step 4: Compute approximate token usage ────────────────────────────────
    approx_tokens = count_tokens_approx(context + question + answer)

    logger.info(
        f"Pipeline complete — {len(retrieval_result.sources)} sources cited, "
        f"~{approx_tokens} tokens used"
    )

    return PipelineResult(
        question=question,
        answer=answer,
        sources=retrieval_result.sources,
        retrieval_result=retrieval_result,
        model_used=settings.model_name,
        approximate_tokens_used=approx_tokens,
    )


@timed
def ingest_documents(file_paths: list[str]) -> dict[str, int | list[str]]:
    """
    Full ingestion pipeline: load PDFs → chunk → embed → store.

    This is the entry point called by the Streamlit upload handler.
    It wires together pdf_loader, text_chunker, and vector_store
    in the correct sequence.

    Args:
        file_paths: List of absolute paths to PDF files on disk.

    Returns:
        Summary dictionary with 'files_processed', 'chunks_added',
        'skipped_files', and 'errors'.
    """
    from src.pdf_loader import load_pdfs
    from src.text_chunker import chunk_documents
    from src.vector_store import add_documents, document_already_indexed

    summary: dict[str, int | list[str]] = {
        "files_processed": 0,
        "chunks_added": 0,
        "skipped_files": [],
        "errors": [],
    }

    if not file_paths:
        return summary

    # ── Load PDFs ─────────────────────────────────────────────────────────────
    from src.pdf_loader import load_pdf
    from src.utils import compute_file_hash

    all_documents = []
    for fp in file_paths:
        try:
            file_hash = compute_file_hash(fp)
            if document_already_indexed(file_hash):
                logger.info(f"Skipping already-indexed file: {fp}")
                summary["skipped_files"].append(str(fp))  # type: ignore[union-attr]
                continue

            result = load_pdf(fp)
            all_documents.extend(result.documents)
            summary["files_processed"] = int(summary["files_processed"]) + 1  # type: ignore[arg-type]

        except Exception as exc:
            logger.error(f"Failed to load {fp}: {exc}")
            summary["errors"].append(f"{fp}: {exc}")  # type: ignore[union-attr]

    if not all_documents:
        logger.info("No new documents to ingest after deduplication check")
        return summary

    # ── Chunk ─────────────────────────────────────────────────────────────────
    chunks = chunk_documents(all_documents)

    # ── Store ─────────────────────────────────────────────────────────────────
    added = add_documents(chunks)
    summary["chunks_added"] = added

    logger.info(
        f"Ingestion complete — {summary['files_processed']} files, "
        f"{added} chunks stored, {len(summary['skipped_files'])} skipped"  # type: ignore[arg-type]
    )
    return summary
