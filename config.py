import os
import re
from pathlib import Path
from typing import Dict, List
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env")  # loads .env once at import time

# ── Model identifiers ─────────────────────────────────────────────────────────
OLLAMA_BASE_URL  = "http://localhost:11434"
LLM_MODEL        = "mistral"
EMBEDDING_MODEL  = "nomic-embed-text"
EMBEDDING_DIM    = 768

# ── Groq & Judge LLMs ─────────────────────────────────────────────────────────
# API keys must be set in .env or environment — never hardcode here.
GROQ_API_KEY          = os.getenv("GROQ_API_KEY", "").strip()
GEMINI_API_KEY        = (os.getenv("GEMINI_API_KEY", "") or os.getenv("GOOGLE_API_KEY", "")).strip()
GROQ_MODEL            = "qwen/qwen3.8-27b"            # fast 27B — retrieval scoring + single-company gen
GROQ_SYNTHESIS_MODEL  = "openai/gpt-oss-120b"         # smart 120B — cross-company comparative synthesis
GROQ_JUDGE_MODEL      = "openai/gpt-oss-120b"         # 120B LLM-as-judge for RAG evaluation
GEMINI_JUDGE_MODEL    = "gemini-3.5-flash-lite"       # fast sub-second fallback LLM-as-judge if Groq TPD throttles

# ── Qdrant ────────────────────────────────────────────────────────────────────
QDRANT_PATH        = str(PROJECT_ROOT / "qdrant_data")
COLLECTION_NAME    = "financial_docs"
SPARSE_VECTOR_NAME = "sparse"

# ── Chunking ──────────────────────────────────────────────────────────────────
CHUNK_SIZE           = 1000
CHUNK_OVERLAP        = 150
MIN_CHUNK_LENGTH     = 100
MAX_TABLE_CHUNK_SIZE = 1500

# ── Retrieval & Reranking ─────────────────────────────────────────────────────
RETRIEVAL_TOP_K    = 8
RERANKER_TOP_K     = 5
RERANKER_MAX_CHARS = 1200

# ── BM25 corpus cache ─────────────────────────────────────────────────────────
BM25_CORPUS_PATH = str(PROJECT_ROOT / "bm25_corpus.pkl")

# ── Domain & Dynamic Company Discovery ────────────────────────────────────────
DATA_DIR = "data"

DEFAULT_COMPANIES: List[str] = [
    "palantir",
    "google",
    "microsoft",
    "apple",
    "jpmorgan",
    "amazon",
]

COMPANY_ALIASES: Dict[str, List[str]] = {
    "amazon":    ["amazon", "amzn", "amazon.com"],
    "apple":     ["apple", "aapl"],
    "google":    ["google", "googl", "goog", "alphabet"],
    "jpmorgan":  ["jpmorgan", "jp morgan", "jpm", "jpmorgan chase"],
    "microsoft": ["microsoft", "msft"],
    "palantir":  ["palantir", "pltr"],
}

COMPANY_LABELS: Dict[str, str] = {
    "amazon":    "Amazon",
    "apple":     "Apple",
    "google":    "Google",
    "jpmorgan":  "JP Morgan",
    "microsoft": "Microsoft",
    "palantir":  "Palantir",
}

_LEGACY_NON_TENK_DIRS = {"engineering", "hr"}


def resolve_data_dir(data_dir: str = DATA_DIR) -> Path:
    path = Path(data_dir)
    if path.exists():
        return path
    candidate = PROJECT_ROOT / data_dir
    if candidate.exists():
        return candidate
    return path


def discover_companies(
    data_dir: str = DATA_DIR,
    include_defaults: bool = True
) -> List[str]:
    """Discover canonical lowercase company IDs from data_dir subdirectories."""
    companies: List[str] = list(DEFAULT_COMPANIES) if include_defaults else []
    seen = set(companies)

    resolved = resolve_data_dir(data_dir)
    if resolved.exists() and resolved.is_dir():
        for entry in sorted(resolved.iterdir(), key=lambda p: p.name.lower()):
            if not entry.is_dir() or entry.name.startswith((".", "_")):
                continue
            cname = entry.name.strip().lower()
            has_pdfs = any(f.suffix.lower() == ".pdf" for f in entry.iterdir() if f.is_file())
            if cname in _LEGACY_NON_TENK_DIRS and not has_pdfs:
                continue
            if cname not in seen:
                companies.append(cname)
                seen.add(cname)

    return companies


COMPANY_LIST: List[str] = discover_companies(DATA_DIR, include_defaults=True)

# ── 10-K section patterns ─────────────────────────────────────────────────────
# Ordered by specificity — 1A before 1, 7A before 7 so specific patterns win.
TENK_SECTION_PATTERNS = [
    (re.compile(r"item\s+1a[\.\s:\-–—]",  re.IGNORECASE), "risk_factors"),
    (re.compile(r"item\s+1b[\.\s:\-–—]",  re.IGNORECASE), "unresolved_comments"),
    (re.compile(r"item\s+1c[\.\s:\-–—]",  re.IGNORECASE), "cybersecurity"),
    (re.compile(r"item\s+1[\.\s:\-–—]",   re.IGNORECASE), "business"),
    (re.compile(r"item\s+2[\.\s:\-–—]",   re.IGNORECASE), "properties"),
    (re.compile(r"item\s+3[\.\s:\-–—]",   re.IGNORECASE), "legal_proceedings"),
    (re.compile(r"item\s+7a[\.\s:\-–—]",  re.IGNORECASE), "quantitative_market_risk"),
    (re.compile(r"item\s+7[\.\s:\-–—]",   re.IGNORECASE), "mda"),
    (re.compile(r"item\s+8[\.\s:\-–—]",   re.IGNORECASE), "financials"),
    (re.compile(r"item\s+9a[\.\s:\-–—]",  re.IGNORECASE), "controls_procedures"),
    (re.compile(r"management['’]?s\s+discussion", re.IGNORECASE), "mda"),
    (re.compile(r"risk\s+factors",         re.IGNORECASE), "risk_factors"),
    (re.compile(r"financial\s+statements", re.IGNORECASE), "financials"),
]

# ── Observability ─────────────────────────────────────────────────────────────
LANGFUSE_ENABLED = False  # set True when Langfuse is configured
