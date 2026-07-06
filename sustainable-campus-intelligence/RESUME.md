# Resume Project Description

## For Internship Applications (AI / Sustainability)

---

### Short Version (50 words — for resume bullet points)

**Sustainable Campus Intelligence Platform** | Python · LangChain · ChromaDB · OpenAI · Streamlit

- Built a production-grade RAG document Q&A system; prevents hallucinations via strict context-grounded prompts
- Engineered full pipeline: PDF ingestion → recursive chunking → local HuggingFace embeddings → ChromaDB vector search → GPT-4o answer generation with source attribution
- Modular clean architecture across 11 Python modules following SOLID principles

---

### Full Version (for portfolio / GitHub / LinkedIn)

**Sustainable Campus Intelligence Platform**
*Python · LangChain 0.2 · ChromaDB · OpenAI GPT-4o · Streamlit · sentence-transformers · PyPDF · loguru · pydantic-settings*

Architected and implemented a full-stack AI document intelligence platform that allows campus sustainability teams to upload PDFs and ask natural language questions. The system retrieves relevant passages using semantic similarity search and generates grounded answers that are strictly restricted to uploaded document content — eliminating hallucinations through prompt engineering.

**Technical Highlights:**
- Implemented a complete **RAG (Retrieval-Augmented Generation)** pipeline from scratch: PDF text extraction (PyPDF), recursive character text splitting with configurable overlap, local embedding generation (all-MiniLM-L6-v2 via HuggingFace sentence-transformers), ChromaDB vector persistence, cosine similarity retrieval, and LLM generation via LangChain's ChatOpenAI wrapper
- Designed a **hallucination prevention** system combining prompt-level grounding constraints, low-temperature generation (T=0.1), and retrieval-restricted context injection
- Built a **SHA-256 document deduplication** system to prevent re-indexing identical PDFs across sessions
- Implemented **source attribution** at chunk granularity — every answer cites document name, page number, and the exact retrieved passage
- Applied **clean architecture** with separation of concerns: 11 single-responsibility modules, no business logic in the UI layer, dependency injection via module-level singletons
- Configured **pydantic-settings** for type-validated, 12-factor-compliant environment variable management
- Added **tenacity retry** with exponential backoff for OpenAI API resilience
- Wrote **structured logging** with loguru including file rotation, compression, and async queue
- Built a **professional Streamlit UI** with custom CSS, session state management, real-time progress feedback, and responsive source citation cards

---

### Technologies Used

| Category | Technologies |
|---|---|
| Language | Python 3.10+ |
| AI/LLM | OpenAI GPT-4o, LangChain 0.2, LangChain-OpenAI |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2), HuggingFaceEmbeddings |
| Vector Store | ChromaDB 0.5, LangChain-Chroma |
| PDF Processing | PyPDF 4 |
| Web Framework | Streamlit 1.35 |
| Configuration | pydantic-settings, python-dotenv |
| Resilience | tenacity (retry with exponential backoff) |
| Logging | loguru (structured, rotating file logs) |
| Data | numpy, pandas, tiktoken |

---

### Key Skills Demonstrated

**AI / ML Engineering**
- Retrieval-Augmented Generation (RAG) system design
- Prompt engineering for hallucination prevention
- Semantic similarity search and embedding-based retrieval
- LLM integration (OpenAI API, LangChain abstractions)
- Local embedding model deployment (HuggingFace sentence-transformers)

**Software Engineering**
- Clean architecture and SOLID principles
- Modular Python package design
- Type-annotated Python (PEP 484 / PEP 526)
- Environment-based configuration (12-factor app methodology)
- Robust error handling and graceful degradation
- Production logging patterns (structured logs, rotation, async writes)
- Deduplication and idempotent data pipelines

**Product / UX**
- Professional Streamlit UI design with custom CSS
- Session state management
- Real-time progress feedback
- Source attribution and explainable AI outputs

**Sustainability Domain**
- Applied to UN SDG frameworks, campus energy reports, carbon audits
- Platform directly supports SDG 4 (Education), SDG 11 (Sustainable Cities), SDG 13 (Climate Action)

---

### Talking Points for Interviews

1. **Why RAG over fine-tuning?** — RAG allows the system to work with any document uploaded at runtime without retraining, making it flexible for diverse campus sustainability documents. Fine-tuning would bake in one document set permanently.

2. **How do you prevent hallucinations?** — Three layers: (1) system prompt explicitly forbids non-contextual answers, (2) LLM only receives retrieved chunks as context, (3) temperature=0.1 keeps generation anchored to retrieved facts.

3. **Why local embeddings?** — All-MiniLM-L6-v2 runs on CPU with no API cost, no latency, and no data leaving the institution's environment — important for sensitive campus documents.

4. **How does deduplication work?** — SHA-256 hash of the file bytes is stored in ChromaDB metadata. On re-upload, we query for that hash before processing — O(1) check that prevents duplicate chunks.

5. **How would you scale this?** — Replace ChromaDB with Pinecone for cloud vector search, add Celery for async ingestion, implement user namespacing for multi-tenant deployments, add a Redis cache for repeated questions.
