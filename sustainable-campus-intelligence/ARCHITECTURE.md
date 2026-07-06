# Architecture — Sustainable Campus Intelligence Platform

## System Overview

The platform follows a **clean layered architecture** with strict separation between:
- **Ingestion layer** (PDF → Chunks → Embeddings → ChromaDB)
- **Retrieval layer** (Query → Similarity Search → Ranked Chunks)
- **Generation layer** (Context + Prompt → LLM → Grounded Answer)
- **Presentation layer** (Streamlit UI — orchestration only, no business logic)

---

## Full Pipeline Diagram

```
╔══════════════════════════════════════════════════════════════════╗
║                   INGESTION PIPELINE                              ║
║                                                                    ║
║  ┌─────────────┐    ┌──────────────┐    ┌──────────────────────┐ ║
║  │  PDF Upload  │──▶ │ Text Extract │──▶ │   Recursive Chunker  │ ║
║  │  (Streamlit) │    │  (PyPDF)     │    │ chunk_size=1000      │ ║
║  └─────────────┘    └──────────────┘    │ overlap=200          │ ║
║                                          └──────────┬───────────┘ ║
║                                                     │             ║
║                                                     ▼             ║
║                                          ┌──────────────────────┐ ║
║                                          │  Embedding Generator  │ ║
║                                          │ all-MiniLM-L6-v2     │ ║
║                                          │ (local, CPU, free)    │ ║
║                                          └──────────┬───────────┘ ║
║                                                     │             ║
║                                                     ▼             ║
║                                          ┌──────────────────────┐ ║
║                                          │      ChromaDB         │ ║
║                                          │  Persistent store     │ ║
║                                          │  ./chroma_db/         │ ║
║                                          └──────────────────────┘ ║
╚══════════════════════════════════════════════════════════════════╝

                              │ (persisted)
                              ▼

╔══════════════════════════════════════════════════════════════════╗
║                   QUERY PIPELINE                                   ║
║                                                                    ║
║  ┌─────────────┐    ┌──────────────┐    ┌──────────────────────┐ ║
║  │ User Query   │──▶ │ Query Embed  │──▶ │  Cosine Similarity   │ ║
║  │ (chat_input) │    │ same model   │    │  Search (Top-K=5)    │ ║
║  └─────────────┘    └──────────────┘    └──────────┬───────────┘ ║
║                                                     │             ║
║                                                     ▼             ║
║                                          ┌──────────────────────┐ ║
║                                          │  Chunk Deduplication  │ ║
║                                          │  + Source Formatting  │ ║
║                                          └──────────┬───────────┘ ║
║                                                     │             ║
╚═════════════════════════════════════════════════════╪════════════╝
                                                      │
                                                      ▼
╔══════════════════════════════════════════════════════════════════╗
║                   GENERATION PIPELINE                              ║
║                                                                    ║
║  ┌──────────────────────────────────────────────────────────────┐ ║
║  │  System Prompt                                                │ ║
║  │  "Answer ONLY from the provided context. No hallucination."   │ ║
║  └──────────────────────────────┬───────────────────────────────┘ ║
║                                 │                                  ║
║  ┌──────────────────────────────┴───────────────────────────────┐ ║
║  │  Human Turn: [Retrieved Context] + [User Question]            │ ║
║  └──────────────────────────────┬───────────────────────────────┘ ║
║                                 │                                  ║
║                                 ▼                                  ║
║                    ┌────────────────────┐                          ║
║                    │   OpenAI GPT-4o    │                          ║
║                    │  temp=0.1          │                          ║
║                    │  max_tokens=1024   │                          ║
║                    └─────────┬──────────┘                          ║
║                              │                                     ║
╚══════════════════════════════╪════════════════════════════════════╝
                               │
                               ▼
╔══════════════════════════════════════════════════════════════════╗
║                   PRESENTATION LAYER                               ║
║                                                                    ║
║   ┌────────────────────┐     ┌───────────────────────────────┐   ║
║   │    Answer Card      │     │      Source Citation Cards     │   ║
║   │  Grounded response  │     │  Document · Page · Chunk text  │   ║
║   └────────────────────┘     └───────────────────────────────┘   ║
╚══════════════════════════════════════════════════════════════════╝
```

---

## Module Dependency Graph

```
app.py
├── src/config.py          (settings singleton)
├── src/logger.py          (loguru wrapper)
├── src/pdf_loader.py      ← src/utils.py, src/config.py, src/logger.py
├── src/rag_pipeline.py
│   ├── src/retriever.py   ← src/vector_store.py, src/embeddings.py
│   ├── src/prompts.py
│   └── src/vector_store.py ← src/embeddings.py, src/config.py
└── src/vector_store.py    (also called directly for stats/clear)
```

---

## Data Flow — Document Ingestion

```
User uploads file.pdf via Streamlit
        │
        ▼
save_uploaded_file()          → writes to ./data/uploads/file.pdf
        │
        ▼
compute_file_hash()           → SHA-256 of file bytes
        │
        ▼
document_already_indexed()    → query ChromaDB for file_hash
        │ (not found)
        ▼
load_pdf()                    → PyPDF extracts text per page
        │                       Document(page_content, metadata={source, page, file_hash})
        ▼
chunk_documents()             → RecursiveCharacterTextSplitter
        │                       adds chunk_index, chunk_id to metadata
        ▼
add_documents()               → get_embedding_model() (cached singleton)
        │                       HuggingFace all-MiniLM-L6-v2 → 384-dim vectors
        ▼
ChromaDB.add_documents()      → upsert with chunk_id as document ID
        │
        ▼
Session state updated         → UI shows "✅ Indexed N files — M chunks stored"
```

---

## Data Flow — Question Answering

```
User types question in chat_input
        │
        ▼
run_rag_pipeline(question)
        │
        ├─ _is_knowledge_base_empty()?
        │       YES → graceful "please upload documents" response
        │       NO  → continue
        │
        ▼
retrieve(query=question, k=5)
        │
        ├─ embed_query()          → 384-dim vector via same HF model
        │
        ├─ ChromaDB.similarity_search()  → cosine distance → top-5 chunks
        │
        ├─ _deduplicate_chunks()  → remove identical chunk_ids
        │
        └─ build context_text     → labelled sections: [Source 1: doc.pdf — Page 3, Chunk 1]
        │
        ▼
get_rag_prompt()              → system (grounding rules) + human (context + question)
        │
        ▼
ChatOpenAI.invoke()           → GPT-4o generates grounded answer
        │
        ▼
PipelineResult                → answer, sources, model_used, approx_tokens
        │
        ▼
Streamlit renders:
  ├─ Answer card (green, left-bordered)
  └─ Source cards (document · page · chunk preview)
```

---

## Technology Selection Rationale

| Component | Choice | Rationale |
|---|---|---|
| Framework | Streamlit | Rapid prototyping; suits data/AI apps; no frontend JS required |
| RAG | LangChain | Industry standard; modular; large ecosystem; production-ready |
| Vector DB | ChromaDB | Zero-infra local persistence; LangChain-native; easy to swap for Pinecone |
| Embeddings | all-MiniLM-L6-v2 | Free, local, no API cost; strong semantic similarity performance |
| LLM | GPT-4o | Best reasoning for grounded Q&A; easily swappable via MODEL_NAME env var |
| PDF | PyPDF | Pure Python; no system dependencies; handles most academic PDFs |
| Config | pydantic-settings | Type-safe, validated, 12-factor compliant configuration |
| Logging | loguru | Structured, colourised, file rotation out of the box |
| Retry | tenacity | Declarative backoff; handles OpenAI rate limits gracefully |

---

## Hallucination Prevention Strategy

The system uses three complementary mechanisms to prevent hallucination:

1. **Prompt-level constraint** — The system prompt explicitly instructs the LLM:
   *"Answer ONLY from the provided document context. If the context does not contain enough information, say so."*

2. **Context injection** — Retrieved chunks are the only information in the prompt.
   The LLM has no opportunity to draw from its training knowledge because the prompt contains all available context.

3. **Low temperature** — `TEMPERATURE=0.1` suppresses creative/speculative generation,
   keeping the model anchored to factual retrieval.

4. **Source attribution** — Every answer is accompanied by the exact chunk(s) it was derived from,
   allowing users to verify claims directly.
