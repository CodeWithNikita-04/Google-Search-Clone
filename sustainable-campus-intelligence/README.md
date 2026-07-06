# 🌱 Sustainable Campus Intelligence Platform

> An AI-powered document intelligence system for sustainability research — built with RAG, LangChain, ChromaDB, and Streamlit.

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35-red.svg)](https://streamlit.io/)
[![LangChain](https://img.shields.io/badge/LangChain-0.2-green.svg)](https://langchain.com/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-0.5-purple.svg)](https://www.trychroma.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 📌 Overview

The **Sustainable Campus Intelligence Platform** is a production-grade Retrieval-Augmented Generation (RAG) application that allows students, sustainability clubs, and campus administrators to upload sustainability-related PDF documents and interrogate them using natural language.

Unlike generic chatbots, every answer is **grounded strictly in the uploaded documents** with full source attribution — eliminating hallucinations and ensuring academic-grade traceability. This makes it ideal for extracting insights from sustainability reports, UN SDG frameworks, campus energy audits, carbon footprint analyses, and policy documents.

---

## ✨ Features

| Feature | Description |
|---|---|
| **Multi-PDF Upload** | Upload one or multiple PDF files simultaneously |
| **Semantic Search** | Cosine similarity search over document embeddings |
| **Grounded Answers** | LLM restricted to retrieved context only — no hallucinations |
| **Source Attribution** | Every answer cites document name, page number, and chunk |
| **Persistent Storage** | ChromaDB persists embeddings across sessions |
| **Local Embeddings** | Uses `sentence-transformers` — no embedding API cost |
| **Modern UI** | Clean, professional Streamlit interface with sidebar |
| **Error Handling** | Graceful error messages throughout the pipeline |

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    STREAMLIT FRONTEND                        │
│              (app.py — UI orchestration layer)               │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────┐
│                   INGESTION PIPELINE                         │
│                                                             │
│   PDF Upload → Text Extraction → Chunking → Embedding       │
│   (pdf_loader.py) (text_chunker.py) (embeddings.py)        │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────┐
│                   VECTOR STORE                               │
│              ChromaDB (vector_store.py)                      │
│         Persistent on-disk embedding storage                 │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────┐
│                   QUERY PIPELINE                             │
│                                                             │
│   User Query → Embedding → Similarity Search → Top-K Chunks │
│                         (retriever.py)                      │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────┐
│                   GENERATION                                 │
│                                                             │
│   Context + Query → Prompt Template → LLM → Answer          │
│   (prompts.py)          (rag_pipeline.py)                   │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────┐
│              ANSWER + SOURCE CITATIONS                       │
│         Document name · Page number · Retrieved chunk        │
└─────────────────────────────────────────────────────────────┘
```

### Component Responsibilities

| File | Responsibility |
|---|---|
| `app.py` | Streamlit UI, session state management, pipeline orchestration |
| `src/config.py` | Centralised configuration from environment variables |
| `src/logger.py` | Structured logging with loguru |
| `src/utils.py` | Reusable utility functions |
| `src/pdf_loader.py` | PDF text extraction with page metadata |
| `src/text_chunker.py` | Recursive character text splitting with overlap |
| `src/embeddings.py` | HuggingFace sentence-transformer embedding wrapper |
| `src/vector_store.py` | ChromaDB persistence: add, query, clear |
| `src/retriever.py` | Semantic similarity retrieval with source metadata |
| `src/prompts.py` | Prompt templates for grounded RAG generation |
| `src/rag_pipeline.py` | End-to-end RAG orchestration: retrieve → generate |

---

## 🚀 Installation

### Prerequisites

- Python 3.10 or higher
- An OpenAI API key ([get one here](https://platform.openai.com/api-keys))

### 1. Clone the repository

```bash
git clone https://github.com/your-username/sustainable-campus-intelligence.git
cd sustainable-campus-intelligence
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate        # Linux / macOS
# venv\Scripts\activate         # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

```bash
cp .env.example .env
# Open .env and add your OPENAI_API_KEY
```

### 5. Run the application

```bash
streamlit run app.py
```

The application will open at `http://localhost:8501`.

---

## ⚙️ Environment Variables

| Variable | Default | Description |
|---|---|---|
| `OPENAI_API_KEY` | *(required)* | Your OpenAI API key |
| `MODEL_NAME` | `gpt-4o` | LLM model for answer generation |
| `MAX_TOKENS` | `1024` | Maximum tokens per response |
| `TEMPERATURE` | `0.1` | LLM temperature (keep low for RAG) |
| `CHROMA_DB_PATH` | `./chroma_db` | ChromaDB persistence directory |
| `CHROMA_COLLECTION_NAME` | `sustainability_docs` | ChromaDB collection name |
| `EMBEDDING_MODEL_NAME` | `all-MiniLM-L6-v2` | HuggingFace embedding model |
| `CHUNK_SIZE` | `1000` | Characters per text chunk |
| `CHUNK_OVERLAP` | `200` | Overlap between consecutive chunks |
| `TOP_K_RESULTS` | `5` | Number of retrieved chunks per query |
| `LOG_LEVEL` | `INFO` | Logging verbosity |
| `UPLOAD_DIR` | `./data/uploads` | Temporary PDF upload directory |

---

## 📁 Folder Structure

```
sustainable-campus-intelligence/
├── app.py                  # Streamlit application entry point
├── requirements.txt        # Pinned Python dependencies
├── README.md               # This file
├── .gitignore              # Git ignore rules
├── .env.example            # Environment variable template
├── LICENSE                 # MIT License
│
├── assets/                 # Static assets (logo, CSS overrides)
├── data/
│   └── uploads/            # Temporary uploaded PDF storage
├── chroma_db/              # ChromaDB persistent vector store
├── screenshots/            # UI screenshots for documentation
│
└── src/
    ├── config.py           # Centralised configuration
    ├── logger.py           # Structured logging setup
    ├── utils.py            # Shared utility functions
    ├── pdf_loader.py       # PDF text extraction
    ├── text_chunker.py     # Document chunking logic
    ├── embeddings.py       # Embedding model wrapper
    ├── vector_store.py     # ChromaDB operations
    ├── retriever.py        # Semantic retrieval
    ├── prompts.py          # LLM prompt templates
    └── rag_pipeline.py     # RAG orchestration
```

---

## 📄 Recommended Test Documents

The following freely available PDFs are ideal for testing:

| Document | Source | Topics |
|---|---|---|
| UN SDGs Progress Report | [un.org](https://unstats.un.org/sdgs/report/2023/) | Global sustainability goals |
| IPCC Sixth Assessment Report (Summary) | [ipcc.ch](https://www.ipcc.ch/report/ar6/syr/) | Climate science |
| AASHE STARS Technical Manual | [aashe.org](https://stars.aashe.org/) | Campus sustainability ratings |
| Princeton University Sustainability Plan | [princeton.edu](https://sustain.princeton.edu) | Campus net-zero strategies |
| EPA Campus Sustainability Guide | [epa.gov](https://www.epa.gov) | Environmental compliance |

---

## 🔮 Future Improvements

- [ ] **Multi-modal support** — process sustainability images, charts, tables via vision models
- [ ] **Hybrid search** — combine BM25 keyword search with semantic vector search
- [ ] **Authentication** — multi-user sessions with document namespacing per user
- [ ] **Export** — download Q&A pairs and source citations as PDF reports
- [ ] **Analytics dashboard** — track query patterns, most-cited documents, coverage gaps
- [ ] **Streaming responses** — token-by-token answer streaming for better UX
- [ ] **Re-ranking** — cross-encoder re-ranking for improved retrieval precision
- [ ] **Evaluation harness** — RAGAS-based automated RAG quality evaluation
- [ ] **Kubernetes deployment** — containerised deployment with Helm charts

---

## 🎓 SDG Alignment

This platform directly supports:

- **SDG 4** — Quality Education (accessible sustainability knowledge)
- **SDG 11** — Sustainable Cities and Communities (campus sustainability planning)
- **SDG 13** — Climate Action (evidence-based climate policy research)
- **SDG 17** — Partnerships for the Goals (shared knowledge infrastructure)

---

## 📋 Resume Description

> **Sustainable Campus Intelligence Platform** | Python · LangChain · ChromaDB · OpenAI · Streamlit
>
> Architected and implemented a production-grade RAG (Retrieval-Augmented Generation) document intelligence platform enabling semantic search and grounded Q&A over sustainability PDF documents. Engineered a modular pipeline covering PDF ingestion, recursive text chunking, local HuggingFace sentence-transformer embeddings, ChromaDB vector persistence, cosine similarity retrieval, and prompt-engineered LLM generation. Implemented strict hallucination prevention by restricting LLM context to retrieved document chunks. Built a professional Streamlit UI with session state management, source citation cards, and real-time feedback. Deployed clean architecture with separation of concerns across 11 modules following SOLID principles.

---

## 👤 Contributing

Pull requests are welcome. For major changes, please open an issue first to discuss what you would like to change.

---

## 📄 License

[MIT](LICENSE) © 2024 Sustainable Campus Intelligence Platform
