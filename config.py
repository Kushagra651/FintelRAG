import re
import os
from dotenv import load_dotenv

load_dotenv()  # loads .env once at import time — all modules that import config get env vars

# ── Model identifiers ─────────────────────────────────────────────────────────
OLLAMA_BASE_URL  = "http://localhost:11434"
LLM_MODEL        = "mistral"
EMBEDDING_MODEL  = "nomic-embed-text"
EMBEDDING_DIM    = 768

# ── Groq ──────────────────────────────────────────────────────────────────────
# GROQ_API_KEY must be set in .env — never hardcode here.
GROQ_API_KEY          = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL            = "llama-3.1-8b-instant"       # fast — used for retrieval scoring + generation
GROQ_SYNTHESIS_MODEL  = "llama-3.3-70b-versatile"    # smart — used only for cross-company synthesis

# ── Qdrant ────────────────────────────────────────────────────────────────────
QDRANT_PATH        = "./qdrant_data"
COLLECTION_NAME    = "financial_docs"
SPARSE_VECTOR_NAME = "sparse"

# ── Chunking ──────────────────────────────────────────────────────────────────
CHUNK_SIZE        = 1000
CHUNK_OVERLAP     = 150
MIN_CHUNK_LENGTH  = 100

# ── Retrieval ─────────────────────────────────────────────────────────────────
# Reduced from 20 — hybrid RRF already produces high-precision candidates;
# reranking 8 good chunks beats reranking 20 mediocre ones.
RETRIEVAL_TOP_K  = 8
RERANKER_TOP_K   = 5

# ── BM25 corpus cache ─────────────────────────────────────────────────────────
# Pickle path avoids re-scrolling 4,737 Qdrant points on every app startup.
BM25_CORPUS_PATH = "./bm25_corpus.pkl"

# ── Domain ────────────────────────────────────────────────────────────────────
COMPANY_LIST = ["palantir", "google", "microsoft", "apple", "jpmorgan"]
DATA_DIR     = "data"

# ── 10-K section patterns ─────────────────────────────────────────────────────
# Ordered by specificity — 1A before 1 so the more specific pattern wins.
TENK_SECTION_PATTERNS = [
    (re.compile(r"item\s+1a[\.\s]",  re.IGNORECASE), "risk_factors"),
    (re.compile(r"item\s+1b[\.\s]",  re.IGNORECASE), "unresolved_comments"),
    (re.compile(r"item\s+1[\.\s]",   re.IGNORECASE), "business"),
    (re.compile(r"item\s+2[\.\s]",   re.IGNORECASE), "properties"),
    (re.compile(r"item\s+3[\.\s]",   re.IGNORECASE), "legal_proceedings"),
    (re.compile(r"item\s+7a[\.\s]",  re.IGNORECASE), "quantitative_market_risk"),
    (re.compile(r"item\s+7[\.\s]",   re.IGNORECASE), "mda"),
    (re.compile(r"item\s+8[\.\s]",   re.IGNORECASE), "financials"),
    (re.compile(r"item\s+9a[\.\s]",  re.IGNORECASE), "controls_procedures"),
    (re.compile(r"management.s\s+discussion", re.IGNORECASE), "mda"),
    (re.compile(r"risk\s+factors",   re.IGNORECASE), "risk_factors"),
    (re.compile(r"financial\s+statements", re.IGNORECASE), "financials"),
]

# ── Observability ─────────────────────────────────────────────────────────────
LANGFUSE_ENABLED = False  # set True when Langfuse is configured