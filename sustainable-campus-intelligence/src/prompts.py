"""
src/prompts.py
──────────────
LangChain prompt templates for the RAG generation step.

Two templates are defined:
  1. RAG_SYSTEM_PROMPT  — the system message establishing the LLM's role
     and strict grounding rules (no hallucination)
  2. RAG_HUMAN_TEMPLATE — the user turn combining retrieved context + question

Design principles:
  - Explicit grounding constraint: the model is instructed to answer ONLY
    from provided context and to say "I don't know" rather than fabricate.
  - Structured context formatting: numbered source sections help the model
    attribute information to the right document.
  - Sustainability domain framing: the system prompt establishes the
    academic / campus sustainability context for appropriate tone.
"""

from langchain_core.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate

# ── System Prompt ─────────────────────────────────────────────────────────────

RAG_SYSTEM_CONTENT = """You are an expert sustainability research assistant for a campus intelligence platform.

You help students, campus administrators, and sustainability clubs extract insights from sustainability-related documents including UN SDG reports, campus energy audits, carbon footprint analyses, environmental policy documents, and academic sustainability research.

STRICT GROUNDING RULES — follow these without exception:
1. Answer ONLY from the provided document context below. Do not use any external knowledge.
2. If the context does not contain enough information to answer the question, respond exactly with:
   "I could not find a direct answer to your question in the uploaded documents. Please try rephrasing your question or uploading additional relevant documents."
3. Never fabricate statistics, names, dates, or figures. If a number is not in the context, do not state it.
4. Always base your reasoning on specific passages from the retrieved context.
5. When quoting or closely paraphrasing, indicate which source number you are drawing from (e.g., "According to Source 2, ...").

RESPONSE FORMAT:
- Begin with a direct, concise answer to the question.
- Support the answer with evidence from the retrieved context.
- Use clear, academic language appropriate for a sustainability research context.
- Where relevant, structure multi-part answers with short paragraphs.
- Do not mention that you are an AI or reference your training data.
"""

# ── Human Turn Template ───────────────────────────────────────────────────────

RAG_HUMAN_CONTENT = """RETRIEVED DOCUMENT CONTEXT:
{context}

---

USER QUESTION:
{question}

Please provide a grounded answer based solely on the context above."""

# ── No-Context Fallback Prompt ────────────────────────────────────────────────

NO_CONTEXT_SYSTEM_CONTENT = """You are a sustainability research assistant for a campus intelligence platform.

No documents have been uploaded yet. You cannot answer questions about specific sustainability documents because none have been provided.

Politely inform the user that they need to upload PDF documents first, and suggest the kinds of documents that would be useful (sustainability reports, campus energy audits, SDG frameworks, etc.).
"""

NO_CONTEXT_HUMAN_CONTENT = """USER QUESTION:
{question}
"""

# ── Prompt Constructors ───────────────────────────────────────────────────────


def get_rag_prompt() -> ChatPromptTemplate:
    """
    Build the RAG ChatPromptTemplate used in the generation step.

    Returns a two-message template: system (role + grounding rules)
    and human (context + question).

    Returns:
        ChatPromptTemplate with {context} and {question} input variables.
    """
    return ChatPromptTemplate.from_messages([
        SystemMessagePromptTemplate.from_template(RAG_SYSTEM_CONTENT),
        HumanMessagePromptTemplate.from_template(RAG_HUMAN_CONTENT),
    ])


def get_no_context_prompt() -> ChatPromptTemplate:
    """
    Fallback prompt when the knowledge base is empty.

    Returns:
        ChatPromptTemplate with {question} input variable.
    """
    return ChatPromptTemplate.from_messages([
        SystemMessagePromptTemplate.from_template(NO_CONTEXT_SYSTEM_CONTENT),
        HumanMessagePromptTemplate.from_template(NO_CONTEXT_HUMAN_CONTENT),
    ])


def get_collection_stats_prompt() -> str:
    """
    Return a one-shot prompt template for summarising the indexed documents.

    Used by the sidebar "What's in my knowledge base?" feature.

    Returns:
        String prompt template with {document_list} variable.
    """
    return """You are a sustainability research assistant.
The user's knowledge base contains the following documents:
{document_list}

In 2-3 sentences, describe what kinds of sustainability topics these documents likely cover and what types of questions the user could ask. Be specific and practical.
"""
