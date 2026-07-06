"""
app.py
──────
Sustainable Campus Intelligence Platform — Streamlit Application Entry Point.

This module contains all UI logic and session state management.
Business logic lives in src/; this file only orchestrates user interactions
and renders results. No direct calls to LangChain, ChromaDB, or OpenAI here.

Run with: streamlit run app.py
"""

import os
import time
from pathlib import Path

import streamlit as st

# ── Page config must be the very first Streamlit call ─────────────────────────
st.set_page_config(
    page_title="Sustainable Campus Intelligence",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get Help": "https://github.com/your-username/sustainable-campus-intelligence",
        "Report a bug": "https://github.com/your-username/sustainable-campus-intelligence/issues",
        "About": "AI-powered RAG platform for campus sustainability documents.",
    },
)

# ── Internal imports (after page config) ─────────────────────────────────────
from src.config import settings
from src.logger import logger
from src.pdf_loader import save_uploaded_file
from src.rag_pipeline import ingest_documents, run_rag_pipeline
from src.utils import format_chunk_preview, get_file_size_mb
from src.vector_store import clear_collection, get_collection_stats


# ─────────────────────────────────────────────────────────────────────────────
# Custom CSS
# ─────────────────────────────────────────────────────────────────────────────

def _inject_css() -> None:
    """Inject custom CSS for a polished, professional appearance."""
    st.markdown(
        """
        <style>
        /* ── Global Typography ── */
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', sans-serif;
        }

        /* ── Hero Header ── */
        .hero-header {
            background: linear-gradient(135deg, #1a472a 0%, #2d6a4f 50%, #40916c 100%);
            border-radius: 16px;
            padding: 2.5rem 2rem;
            margin-bottom: 2rem;
            color: white;
        }
        .hero-header h1 {
            font-size: 2rem;
            font-weight: 700;
            margin: 0 0 0.5rem 0;
            letter-spacing: -0.5px;
        }
        .hero-header p {
            font-size: 1rem;
            opacity: 0.85;
            margin: 0;
            font-weight: 300;
        }

        /* ── Answer Card ── */
        .answer-card {
            background: #f0fdf4;
            border-left: 5px solid #22c55e;
            border-radius: 0 12px 12px 0;
            padding: 1.5rem;
            margin: 1.5rem 0;
            line-height: 1.7;
        }
        .answer-card-header {
            font-size: 0.75rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #166534;
            margin-bottom: 0.75rem;
        }
        .answer-text {
            font-size: 1rem;
            color: #111827;
            line-height: 1.75;
        }

        /* ── Source Card ── */
        .source-card {
            background: #ffffff;
            border: 1px solid #e5e7eb;
            border-radius: 12px;
            padding: 1rem 1.25rem;
            margin-bottom: 0.75rem;
            transition: box-shadow 0.2s ease;
        }
        .source-card:hover {
            box-shadow: 0 4px 12px rgba(0,0,0,0.08);
        }
        .source-badge {
            display: inline-block;
            background: #dcfce7;
            color: #166534;
            font-size: 0.7rem;
            font-weight: 600;
            padding: 0.2rem 0.6rem;
            border-radius: 999px;
            margin-bottom: 0.5rem;
            letter-spacing: 0.04em;
            text-transform: uppercase;
        }
        .source-title {
            font-size: 0.85rem;
            font-weight: 600;
            color: #374151;
            margin-bottom: 0.35rem;
        }
        .source-preview {
            font-size: 0.8rem;
            color: #6b7280;
            line-height: 1.6;
            font-style: italic;
        }

        /* ── Stats Pills ── */
        .stat-pill {
            display: inline-block;
            background: #f3f4f6;
            color: #374151;
            font-size: 0.75rem;
            font-weight: 500;
            padding: 0.3rem 0.75rem;
            border-radius: 999px;
            margin: 0.15rem;
        }

        /* ── Upload Zone ── */
        .upload-hint {
            font-size: 0.8rem;
            color: #9ca3af;
            text-align: center;
            margin-top: 0.5rem;
        }

        /* ── Dividers ── */
        .section-divider {
            border: none;
            border-top: 1px solid #e5e7eb;
            margin: 1.5rem 0;
        }

        /* ── Empty State ── */
        .empty-state {
            text-align: center;
            padding: 3rem 2rem;
            color: #9ca3af;
        }
        .empty-state-icon {
            font-size: 3rem;
            display: block;
            margin-bottom: 1rem;
        }

        /* ── Streamlit overrides ── */
        .stButton > button {
            border-radius: 8px;
            font-weight: 500;
        }
        div[data-testid="stSidebarContent"] {
            padding-top: 1.5rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Session State Initialisation
# ─────────────────────────────────────────────────────────────────────────────

def _init_session_state() -> None:
    """Initialise all session state keys with safe default values."""
    defaults: dict[str, object] = {
        "messages": [],               # Chat history [{role, content, sources}]
        "indexed_files": [],          # Filenames of successfully indexed PDFs
        "last_result": None,          # Most recent PipelineResult
        "ingestion_complete": False,  # Whether at least one file is indexed
    }
    for key, default in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = default


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────

def _render_sidebar() -> None:
    """Render the sidebar: upload panel, knowledge base stats, and controls."""
    with st.sidebar:
        # ── Logo / Brand ──────────────────────────────────────────────────────
        st.markdown(
            """
            <div style="text-align:center; padding-bottom:1rem;">
                <span style="font-size:2.5rem;">🌱</span>
                <div style="font-weight:700; font-size:1rem; color:#166534; margin-top:0.3rem;">
                    Campus Intelligence
                </div>
                <div style="font-size:0.7rem; color:#9ca3af; margin-top:0.2rem;">
                    Powered by RAG + OpenAI
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.divider()

        # ── Document Upload ───────────────────────────────────────────────────
        st.markdown("### 📄 Upload Documents")
        st.markdown(
            "<div class='upload-hint'>Upload sustainability PDFs to build your knowledge base.</div>",
            unsafe_allow_html=True,
        )

        uploaded_files = st.file_uploader(
            label="Choose PDF files",
            type=["pdf"],
            accept_multiple_files=True,
            label_visibility="collapsed",
            help="Supported: PDF files up to 200 MB each.",
        )

        if uploaded_files:
            _handle_file_upload(uploaded_files)

        st.divider()

        # ── Knowledge Base Stats ──────────────────────────────────────────────
        st.markdown("### 🗂️ Knowledge Base")
        _render_knowledge_base_stats()

        st.divider()

        # ── Controls ──────────────────────────────────────────────────────────
        st.markdown("### ⚙️ Controls")

        col1, col2 = st.columns(2)
        with col1:
            if st.button("🗑️ Clear KB", use_container_width=True, help="Remove all indexed documents"):
                _handle_clear_knowledge_base()

        with col2:
            if st.button("💬 New Chat", use_container_width=True, help="Clear conversation history"):
                st.session_state.messages = []
                st.session_state.last_result = None
                st.rerun()

        st.divider()

        # ── Configuration Info ────────────────────────────────────────────────
        with st.expander("⚙️ Configuration", expanded=False):
            st.markdown(f"""
            | Setting | Value |
            |---|---|
            | Model | `{settings.model_name}` |
            | Embedding | `{settings.embedding_model_name}` |
            | Chunk Size | `{settings.chunk_size}` chars |
            | Overlap | `{settings.chunk_overlap}` chars |
            | Top-K | `{settings.top_k_results}` chunks |
            """)


def _handle_file_upload(uploaded_files: list) -> None:
    """
    Process uploaded Streamlit file objects: save → ingest → update state.

    Args:
        uploaded_files: List of Streamlit UploadedFile objects.
    """
    new_files = [
        f for f in uploaded_files
        if f.name not in st.session_state.indexed_files
    ]

    if not new_files:
        st.sidebar.info("All uploaded files are already in the knowledge base.")
        return

    with st.sidebar:
        with st.spinner(f"Processing {len(new_files)} file(s)…"):
            saved_paths = []
            for uf in new_files:
                try:
                    path = save_uploaded_file(uf, settings.upload_dir)
                    saved_paths.append(str(path))
                except Exception as exc:
                    st.error(f"Failed to save '{uf.name}': {exc}")
                    logger.error(f"File save error: {exc}")

            if saved_paths:
                try:
                    summary = ingest_documents(saved_paths)

                    processed = summary.get("files_processed", 0)
                    chunks = summary.get("chunks_added", 0)
                    skipped = summary.get("skipped_files", [])
                    errors = summary.get("errors", [])

                    if processed:
                        new_names = [Path(p).name for p in saved_paths]
                        st.session_state.indexed_files.extend(new_names)
                        st.session_state.ingestion_complete = True
                        st.success(
                            f"✅ Indexed {processed} file(s) — {chunks} chunks stored."
                        )
                        logger.info(f"Ingestion summary: {summary}")

                    if skipped:
                        st.info(f"ℹ️ {len(skipped)} file(s) already indexed — skipped.")

                    for err in errors:
                        st.error(f"Error: {err}")

                except Exception as exc:
                    st.error(f"Ingestion failed: {exc}")
                    logger.exception("Ingestion pipeline error")


def _render_knowledge_base_stats() -> None:
    """Render the knowledge base statistics panel in the sidebar."""
    try:
        stats = get_collection_stats()
        total_chunks = stats.get("total_chunks", 0)
        unique_sources = stats.get("unique_sources", [])

        if total_chunks == 0:
            st.markdown(
                """
                <div class='empty-state' style="padding:1.5rem 0;">
                    <span class='empty-state-icon'>📭</span>
                    <div style="font-size:0.85rem;">No documents indexed yet.</div>
                    <div style="font-size:0.75rem; margin-top:0.3rem;">Upload PDFs above to get started.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            return

        st.markdown(
            f"""
            <div>
                <span class='stat-pill'>📦 {total_chunks} chunks</span>
                <span class='stat-pill'>📄 {len(unique_sources)} document(s)</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if unique_sources:
            st.markdown("<br>", unsafe_allow_html=True)
            for source in unique_sources:
                st.markdown(
                    f"<div style='font-size:0.75rem; color:#6b7280; padding:0.15rem 0;'>📄 {source}</div>",
                    unsafe_allow_html=True,
                )

    except Exception as exc:
        st.warning(f"Could not load knowledge base stats: {exc}")
        logger.warning(f"Stats panel error: {exc}")


def _handle_clear_knowledge_base() -> None:
    """Clear all documents from ChromaDB and reset session state."""
    try:
        clear_collection()
        st.session_state.indexed_files = []
        st.session_state.messages = []
        st.session_state.last_result = None
        st.session_state.ingestion_complete = False
        st.sidebar.success("✅ Knowledge base cleared.")
        logger.info("Knowledge base cleared by user")
        time.sleep(0.5)
        st.rerun()
    except Exception as exc:
        st.sidebar.error(f"Failed to clear knowledge base: {exc}")
        logger.error(f"Clear KB error: {exc}")


# ─────────────────────────────────────────────────────────────────────────────
# Main Content
# ─────────────────────────────────────────────────────────────────────────────

def _render_hero() -> None:
    """Render the hero header banner."""
    st.markdown(
        """
        <div class='hero-header'>
            <h1>🌱 Sustainable Campus Intelligence Platform</h1>
            <p>Upload sustainability documents and ask questions — answers grounded in your documents, with full source attribution.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_chat_history() -> None:
    """Render all previous Q&A exchanges from session history."""
    messages = st.session_state.get("messages", [])

    if not messages:
        _render_empty_state()
        return

    for message in messages:
        role = message["role"]

        if role == "user":
            with st.chat_message("user", avatar="👤"):
                st.markdown(message["content"])

        elif role == "assistant":
            with st.chat_message("assistant", avatar="🌱"):
                _render_answer_card(message["content"])
                if message.get("sources"):
                    _render_source_citations(message["sources"])


def _render_empty_state() -> None:
    """Render the welcome empty state when no messages exist."""
    st.markdown(
        """
        <div class='empty-state'>
            <span class='empty-state-icon'>🌿</span>
            <div style="font-size:1.1rem; font-weight:600; color:#374151; margin-bottom:0.5rem;">
                Ask a question about your sustainability documents
            </div>
            <div style="font-size:0.85rem; color:#9ca3af;">
                Upload PDFs in the sidebar, then type your question below.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Show example questions
    st.markdown("#### 💡 Example questions")
    example_questions = [
        "What are the main greenhouse gas reduction targets in this report?",
        "How does this campus plan to achieve net-zero carbon emissions?",
        "What renewable energy initiatives are described in the document?",
        "Which SDGs does this sustainability strategy align with?",
        "What is the current energy consumption profile of the campus?",
    ]

    cols = st.columns(2)
    for i, question in enumerate(example_questions):
        with cols[i % 2]:
            if st.button(
                f"💬 {question}",
                key=f"example_{i}",
                use_container_width=True,
            ):
                _process_question(question)


def _render_answer_card(answer: str) -> None:
    """Render the answer text in a styled green card."""
    st.markdown(
        f"""
        <div class='answer-card'>
            <div class='answer-card-header'>🤖 AI Answer (Grounded in Documents)</div>
            <div class='answer-text'>{answer}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_source_citations(sources: list[dict]) -> None:
    """Render source reference cards below an answer."""
    if not sources:
        return

    st.markdown(
        f"<div style='font-size:0.85rem; font-weight:600; color:#374151; margin:1rem 0 0.5rem 0;'>"
        f"📚 {len(sources)} Source Reference(s)</div>",
        unsafe_allow_html=True,
    )

    for i, source in enumerate(sources, start=1):
        preview = format_chunk_preview(source.get("full_content", ""), max_chars=200)
        citation = source.get("citation_label", "Unknown source")
        doc_name = source.get("document_name", "")
        page = source.get("page_number", "?")

        st.markdown(
            f"""
            <div class='source-card'>
                <span class='source-badge'>Source {i}</span>
                <div class='source-title'>📄 {citation}</div>
                <div class='source-preview'>"{preview}"</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _process_question(question: str) -> None:
    """
    Execute the RAG pipeline for a question and update session state.

    Args:
        question: User's natural language question string.
    """
    if not question.strip():
        return

    # Add user message to history
    st.session_state.messages.append({
        "role": "user",
        "content": question,
    })

    # Show user message immediately
    with st.chat_message("user", avatar="👤"):
        st.markdown(question)

    # Run pipeline with loading indicator
    with st.chat_message("assistant", avatar="🌱"):
        with st.spinner("Searching documents and generating answer…"):
            try:
                result = run_rag_pipeline(question)
                st.session_state.last_result = result
            except Exception as exc:
                logger.exception(f"Pipeline error for question: '{question}'")
                st.error(f"An unexpected error occurred: {exc}")
                return

        # Render the answer
        _render_answer_card(result.answer)

        # Render sources
        if result.has_sources:
            sources_serialisable = [
                {
                    "document_name": s.document_name,
                    "page_number": s.page_number,
                    "chunk_index": s.chunk_index,
                    "content_preview": s.content_preview,
                    "full_content": s.full_content,
                    "citation_label": s.citation_label,
                }
                for s in result.sources
            ]
            _render_source_citations(sources_serialisable)
        else:
            sources_serialisable = []

        # Render token/model info
        if result.approximate_tokens_used > 0:
            st.markdown(
                f"<div style='font-size:0.72rem; color:#9ca3af; margin-top:0.75rem;'>"
                f"Model: {result.model_used} · ~{result.approximate_tokens_used:,} tokens</div>",
                unsafe_allow_html=True,
            )

    # Persist assistant message to history
    st.session_state.messages.append({
        "role": "assistant",
        "content": result.answer,
        "sources": sources_serialisable if result.has_sources else [],
    })


def _render_question_input() -> None:
    """Render the chat input at the bottom of the page."""
    question = st.chat_input(
        placeholder="Ask a question about your sustainability documents…",
        key="question_input",
    )
    if question:
        _process_question(question)


# ─────────────────────────────────────────────────────────────────────────────
# Application Entry Point
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    """
    Main application function. Called by Streamlit on every re-render.

    Rendering order:
      1. Custom CSS injection
      2. Session state initialisation
      3. Sidebar (upload + KB stats + controls)
      4. Main area (hero → chat history → question input)
    """
    _inject_css()
    _init_session_state()
    _render_sidebar()

    # ── Main content area ─────────────────────────────────────────────────────
    _render_hero()

    # API key check — surface early so users aren't confused by later failures
    if not settings.openai_api_key or settings.openai_api_key.startswith("sk-..."):
        st.warning(
            "⚠️ **OpenAI API key not configured.** "
            "Copy `.env.example` to `.env` and add your key. "
            "Document indexing works without an API key, but question answering requires one.",
            icon="⚠️",
        )

    _render_chat_history()
    _render_question_input()


if __name__ == "__main__":
    main()
