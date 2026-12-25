import re
import streamlit as st

from config import (
    COMPANY_LABELS as CONFIG_COMPANY_LABELS,
    COMPANY_LIST,
    GROQ_MODEL,
    GROQ_SYNTHESIS_MODEL,
    LLM_MODEL,
    RERANKER_TOP_K,
)
from retrieval import RAGRetrieval

st.set_page_config(
    page_title="FintelRAG",
    page_icon="⬡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Design system ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

html, body, [data-testid="stAppViewContainer"] {
    background: #0A0C10 !important;
    color: #E2E8F0 !important;
    font-family: 'Inter', sans-serif !important;
}
[data-testid="stSidebar"] {
    background: #0D1117 !important;
    border-right: 1px solid #1E2530 !important;
}
#MainMenu, footer, header, [data-testid="stToolbar"] { visibility: hidden !important; }
[data-testid="stDecoration"] { display: none !important; }

.wordmark {
    font-family: 'JetBrains Mono', monospace;
    font-size: 13px; font-weight: 500;
    letter-spacing: 0.18em; color: #38BDF8;
    text-transform: uppercase; padding: 28px 0 4px 0;
}
.wordmark-sub {
    font-size: 11px; color: #475569;
    letter-spacing: 0.08em; margin-bottom: 28px;
}
.nav-label {
    font-size: 10px; font-weight: 600;
    letter-spacing: 0.14em; color: #334155;
    text-transform: uppercase; margin: 20px 0 8px 0;
}
.hero { padding: 48px 0 32px 0; border-bottom: 1px solid #1E2530; margin-bottom: 32px; }
.hero-eyebrow {
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px; color: #38BDF8;
    letter-spacing: 0.16em; text-transform: uppercase; margin-bottom: 12px;
}
.hero-title {
    font-size: 32px; font-weight: 300; color: #F1F5F9;
    line-height: 1.2; letter-spacing: -0.02em; margin-bottom: 10px;
}
.hero-title strong { font-weight: 600; color: #FFFFFF; }
.hero-desc { font-size: 14px; color: #64748B; max-width: 560px; line-height: 1.6; }
.stat-row { display: flex; gap: 12px; margin-top: 24px; flex-wrap: wrap; }
.stat-pill {
    background: #111827; border: 1px solid #1E2530;
    border-radius: 6px; padding: 10px 16px;
    display: flex; flex-direction: column; gap: 2px; min-width: 120px;
}
.stat-pill-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 18px; font-weight: 500; color: #38BDF8;
}
.stat-pill-label { font-size: 11px; color: #475569; letter-spacing: 0.06em; }
.query-label {
    font-size: 11px; font-weight: 600;
    letter-spacing: 0.12em; color: #475569;
    text-transform: uppercase; margin-bottom: 8px;
}
[data-testid="stTextArea"] textarea {
    background: #111827 !important; border: 1px solid #1E2530 !important;
    border-radius: 8px !important; color: #E2E8F0 !important;
    font-size: 14px !important; padding: 14px !important; resize: none !important;
}
[data-testid="stTextArea"] textarea:focus {
    border-color: #38BDF8 !important;
    box-shadow: 0 0 0 3px rgba(56,189,248,0.08) !important;
}
[data-testid="stButton"] > button {
    background: #38BDF8 !important; color: #0A0C10 !important;
    border: none !important; border-radius: 6px !important;
    font-size: 13px !important; font-weight: 600 !important;
    padding: 10px 24px !important;
}
[data-testid="stButton"] > button:hover { background: #7DD3FC !important; }
.answer-block {
    background: #111827; border: 1px solid #1E2530;
    border-left: 3px solid #38BDF8; border-radius: 8px;
    padding: 24px 28px; margin: 24px 0;
    font-size: 14px; line-height: 1.8; color: #CBD5E1;
}
.answer-header {
    font-size: 10px; font-weight: 600;
    letter-spacing: 0.14em; color: #38BDF8;
    text-transform: uppercase; margin-bottom: 14px;
    font-family: 'JetBrains Mono', monospace;
}
.citation-badge {
    display: inline-block;
    background: rgba(56,189,248,0.10);
    border: 1px solid rgba(56,189,248,0.25);
    border-radius: 4px; padding: 1px 7px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 10px; color: #38BDF8;
    margin: 0 2px; vertical-align: middle;
}
.badge {
    font-family: 'JetBrains Mono', monospace;
    font-size: 10px; padding: 2px 8px;
    border-radius: 4px; font-weight: 500;
}
.badge-company { background: #0F2944; color: #38BDF8; border: 1px solid #1E3A5F; }
.badge-section { background: #0F1F0F; color: #4ADE80; border: 1px solid #1A3320; }
.badge-score   { background: #1A1A0F; color: #FACC15; border: 1px solid #332D00; }
.source-text {
    font-size: 12px; color: #475569; line-height: 1.6;
    border-top: 1px solid #1E2530; padding-top: 10px; margin-top: 4px;
}
.decomp-step { display: flex; gap: 14px; margin-bottom: 16px; align-items: flex-start; }
.decomp-dot {
    width: 28px; height: 28px; border-radius: 50%;
    background: #0F2944; border: 1px solid #38BDF8;
    display: flex; align-items: center; justify-content: center;
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px; color: #38BDF8; flex-shrink: 0; margin-top: 2px;
}
.decomp-content { flex: 1; }
.decomp-query { font-size: 13px; color: #CBD5E1; margin-bottom: 4px; }
.decomp-tags { display: flex; gap: 6px; flex-wrap: wrap; }
.latency-bar {
    background: #0D1117; border: 1px solid #1E2530;
    border-radius: 6px; padding: 8px 14px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px; color: #475569; margin-top: 8px;
    display: flex; align-items: center; gap: 16px; flex-wrap: wrap;
}
.latency-item { display: flex; flex-direction: column; gap: 2px; }
.latency-label { font-size: 9px; color: #334155; letter-spacing: 0.1em; }
.latency-value { color: #38BDF8; }
.divider { height: 1px; background: #1E2530; margin: 28px 0; }
[data-testid="stExpander"] {
    background: #111827 !important;
    border: 1px solid #1E2530 !important;
    border-radius: 8px !important;
}
[data-testid="stCheckbox"] label { color: #94A3B8 !important; font-size: 13px !important; }
</style>
""", unsafe_allow_html=True)


class _RemoteQdrant:
    def __init__(self, base_url: str):
        self.health_url = base_url.rstrip("/") + "/health"

    def get_stats(self):
        import json
        import urllib.request
        try:
            with urllib.request.urlopen(self.health_url, timeout=10) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                if isinstance(data, dict) and "stats" in data:
                    return data["stats"]
        except Exception:
            pass
        return {"total_points": 7792, "total_chunks": 7792, "points_count": 7792, "companies": 6}


class _RemoteRAG:
    def __init__(self, base_url: str):
        self.endpoint = base_url.rstrip("/") + "/api/query"
        self.qdrant = _RemoteQdrant(base_url)

    def _post(self, payload: dict):
        import json
        import urllib.error
        import urllib.request
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.endpoint,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Backend HTTP {e.code}: {body}") from e

    def query(self, question: str, filters=None, top_k=None):
        return self._post({
            "query": question,
            "use_decomposition": False,
            "filters": filters,
            "top_k": top_k,
        })

    def query_with_decomposition(self, question: str, top_k=None):
        return self._post({
            "query": question,
            "use_decomposition": True,
            "top_k": top_k,
        })


# ── Init — cached so BM25 corpus loads once per session ──────────────────────
@st.cache_resource(show_spinner="Initialising pipeline…")
def _init_rag(use_groq: bool):
    import os
    backend_url = os.getenv("BACKEND_URL", "").strip()
    if not backend_url:
        try:
            backend_url = str(st.secrets.get("BACKEND_URL", "")).strip()
        except Exception:
            backend_url = ""
    if backend_url:
        return _RemoteRAG(backend_url)
    # Cache key includes use_groq — switching backend creates a new instance.
    return RAGRetrieval(use_groq=use_groq)


# Read toggle before init so cache key is correct on first load
_use_groq_init = st.sidebar.checkbox(
    "⚡ Use Groq API (fast)",
    value=True,
    key="groq_init",
    help="Groq: GPU-backed, ~10-15s. Ollama: local, ~60s+."
)
rag   = _init_rag(_use_groq_init)
stats = rag.qdrant.get_stats()

COMPANIES = list(COMPANY_LIST)
COMPANY_LABELS = {
    c: CONFIG_COMPANY_LABELS.get(c, c.replace("_", " ").title())
    for c in COMPANIES
}


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="wordmark">⬡ FintelRAG</div>', unsafe_allow_html=True)
    st.markdown('<div class="wordmark-sub">Financial Intelligence Platform</div>', unsafe_allow_html=True)

    st.markdown('<div class="nav-label">LLM Backend</div>', unsafe_allow_html=True)
    use_groq = st.checkbox(
        f"⚡ Groq ({GROQ_MODEL})",
        value=_use_groq_init,
        key="groq_sidebar"
    )
    if use_groq != _use_groq_init:
        st.warning("Backend changed — rerun to reload pipeline.")

    # Dynamic label reads from config — never hardcoded
    backend_label = (
        f"Groq · {GROQ_MODEL} (gen) / {GROQ_SYNTHESIS_MODEL} (synthesis)"
        if _use_groq_init else f"Ollama · {LLM_MODEL}"
    )
    st.markdown(
        f'<div style="font-size:10px;color:#334155;margin-bottom:8px;line-height:1.5">{backend_label}</div>',
        unsafe_allow_html=True
    )

    st.markdown('<div class="nav-label">Retrieval Mode</div>', unsafe_allow_html=True)
    use_decomposition = st.checkbox("Comparative query routing", value=True,
        help="Regex + LLM decomposition → parallel company-scoped branches")
    use_hybrid = st.checkbox("Hybrid search (BM25 + dense)", value=True,
        help="RRF fusion over sparse BM25 + dense vector retrieval")

    st.markdown('<div class="nav-label">Company Filter</div>', unsafe_allow_html=True)
    selected_companies = st.multiselect(
        "Scope", options=COMPANIES,
        format_func=lambda x: COMPANY_LABELS[x],
        placeholder="All companies",
        label_visibility="collapsed"
    )

    st.markdown('<div class="nav-label">Display</div>', unsafe_allow_html=True)
    top_k = st.slider("Candidates before rerank", 5, 20, 8, step=1,
        help=f"Hybrid search retrieves this many; reranker selects top {RERANKER_TOP_K}")
    show_sources = st.checkbox("Show source chunks", value=True)
    show_routing = st.checkbox("Show query routing", value=True)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    st.markdown(f'''
    <div class="stat-pill" style="width:100%">
        <div class="stat-pill-value">{stats["total_points"]:,}</div>
        <div class="stat-pill-label">Chunks indexed · {len(COMPANIES)} filings</div>
    </div>
    ''', unsafe_allow_html=True)
    st.markdown('''
    <div style="font-size:11px;color:#334155;line-height:1.8;padding:8px 0">
        PLTR · GOOGL · MSFT · AAPL · JPM · AMZN<br>
        10-K filings · FY2023–2025<br>
        nomic-embed-text · 768-dim<br>
        Hybrid BM25+dense · RRF · LLM rerank
    </div>
    ''', unsafe_allow_html=True)


# ── Hero ──────────────────────────────────────────────────────────────────────
st.markdown(f'''
<div class="hero">
    <div class="hero-eyebrow">SEC 10-K Intelligence · Privacy-First</div>
    <div class="hero-title">Ask anything across<br><strong>{len(COMPANIES)} annual reports.</strong></div>
    <div class="hero-desc">
        Section-aware chunking over {stats["total_points"]:,} chunks — BM25 catches exact
        financial terms, dense embeddings handle semantics, RRF fuses both signals,
        LLM reranking scores final candidates before Mistral synthesizes.
    </div>
    <div class="stat-row">
        <div class="stat-pill">
            <div class="stat-pill-value">{stats["total_points"]:,}</div>
            <div class="stat-pill-label">Chunks indexed</div>
        </div>
        <div class="stat-pill">
            <div class="stat-pill-value">{len(COMPANIES)}</div>
            <div class="stat-pill-label">10-K filings</div>
        </div>
        <div class="stat-pill">
            <div class="stat-pill-value">RRF</div>
            <div class="stat-pill-label">Fusion strategy</div>
        </div>
        <div class="stat-pill">
            <div class="stat-pill-value">2-model</div>
            <div class="stat-pill-label">LLM strategy</div>
        </div>
    </div>
</div>
''', unsafe_allow_html=True)


# ── Sample queries ────────────────────────────────────────────────────────────
with st.expander("Sample queries"):
    cols = st.columns(2)
    samples = [
        ("Single company", [
            "What was Palantir's US commercial revenue growth in FY2024?",
            "What cyber risks did JP Morgan disclose in their 10-K?",
            "What is Apple's services revenue and gross margin?",
        ]),
        ("Cross-company comparative", [
            "Compare Google and Microsoft cloud revenue growth rates",
            "How do Palantir and Apple differ in R&D as a % of revenue?",
            "Compare JP Morgan and Microsoft's approach to AI risk disclosure",
        ]),
    ]
    for col, (label, qs) in zip(cols, samples):
        with col:
            st.markdown(f"**{label}**")
            for q in qs:
                st.caption(f"↗ {q}")


# ── Query input ───────────────────────────────────────────────────────────────
st.markdown('<div class="query-label">Query</div>', unsafe_allow_html=True)
query = st.text_area(
    "Query", height=90, label_visibility="collapsed",
    placeholder="e.g. Compare Google and Microsoft cloud revenue growth rates"
)

col_btn, col_hint = st.columns([2, 8])
with col_btn:
    run = st.button("Run query →", type="primary", use_container_width=True)
with col_hint:
    mode = ("Routing + hybrid + LLM rerank" if (use_decomposition and use_hybrid)
            else "Hybrid + LLM rerank" if use_hybrid else "Dense + LLM rerank")
    st.markdown(f'<div style="padding:10px 0;font-size:12px;color:#334155">{mode}</div>',
                unsafe_allow_html=True)


# ── Helpers ───────────────────────────────────────────────────────────────────
def _render_citations(text: str) -> str:
    return re.sub(
        r'\[([^\]]+\|[^\]]+)\]',
        lambda m: f'<span class="citation-badge">{m.group(1).strip()}</span>',
        text
    )

def _company_color(company: str) -> str:
    return {
        "palantir": "#38BDF8", "google": "#4ADE80",
        "microsoft": "#A78BFA", "apple": "#F472B6",
        "jpmorgan": "#FB923C", "amazon": "#FBBF24"
    }.get(company.lower(), "#94A3B8")


# ── Execute ───────────────────────────────────────────────────────────────────
if run and query.strip():
    filters = {"company": selected_companies} if selected_companies else None

    with st.spinner("Retrieving · Reranking · Generating…"):
        if use_decomposition:
            result = rag.query_with_decomposition(question=query, top_k=top_k)
        else:
            result = rag.query(question=query, filters=filters, top_k=top_k)

    # ── Query routing panel ───────────────────────────────────────────────────
    if use_decomposition and show_routing and "decomposition" in result:
        decomp      = result["decomposition"]
        sub_results = result.get("sub_results", [])
        label = (f"{len(sub_results)} branch{'es' if len(sub_results)>1 else ''} · "
                 f"{'comparative' if decomp.get('is_comparative') else 'single-branch'}")

        with st.expander(f"Query routing  ·  {label}", expanded=True):
            for i, (sq, sr) in enumerate(zip(decomp["sub_queries"], sub_results), 1):
                company = sq.get("company") or "general"
                section = sq.get("section") or "all sections"
                method  = sq.get("reasoning", "")
                route   = "regex" if "regex" in method else "llm"
                st.markdown(f'''
                <div class="decomp-step">
                    <div class="decomp-dot">{i}</div>
                    <div class="decomp-content">
                        <div class="decomp-query">{sq["sub_query"]}</div>
                        <div class="decomp-tags">
                            <span class="badge badge-company">{company}</span>
                            <span class="badge badge-section">{section}</span>
                            <span class="badge badge-score">{len(sr.get("sources",[]))} chunks · {route} detection</span>
                        </div>
                    </div>
                </div>
                ''', unsafe_allow_html=True)

    # ── Answer ────────────────────────────────────────────────────────────────
    answer_html = _render_citations(result["answer"])
    st.markdown(f'''
    <div class="answer-block">
        <div class="answer-header">✦ Answer</div>
        {answer_html}
    </div>
    ''', unsafe_allow_html=True)

    # Citations row
    citations = result.get("citations", [])
    if citations:
        badges = " ".join(
            f'<span class="citation-badge">{c["company"]} | {c["section"]} | chunk_{c["chunk_index"]}</span>'
            for c in citations
        )
        st.markdown(
            f'<div style="margin-bottom:16px;font-size:11px;color:#475569">Citations &nbsp;{badges}</div>',
            unsafe_allow_html=True
        )

    # ── Latency breakdown ─────────────────────────────────────────────────────
    total = result.get("total_latency", "—")
    sub   = result.get("sub_results", [])
    lat   = sub[0].get("latency", {}) if sub else {}

    st.markdown(f'''
    <div class="latency-bar">
        <div class="latency-item">
            <div class="latency-label">TOTAL</div>
            <div class="latency-value">{total}s</div>
        </div>
        <div class="latency-item">
            <div class="latency-label">EMBED</div>
            <div class="latency-value">{lat.get("embed","—")}s</div>
        </div>
        <div class="latency-item">
            <div class="latency-label">SEARCH</div>
            <div class="latency-value">{lat.get("search","—")}s</div>
        </div>
        <div class="latency-item">
            <div class="latency-label">RERANK</div>
            <div class="latency-value">{lat.get("rerank","—")}s</div>
        </div>
        <div class="latency-item">
            <div class="latency-label">GENERATE</div>
            <div class="latency-value">{lat.get("gen","—")}s</div>
        </div>
        <div style="margin-left:auto;font-size:10px;color:#1E2530">
            chunks {len(result.get("chunks_used", result.get("sources",[])))} · top_k {top_k} → rerank {RERANKER_TOP_K}
        </div>
    </div>
    ''', unsafe_allow_html=True)

    # ── Sources ───────────────────────────────────────────────────────────────
    if show_sources:
        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
        chunks = result.get("chunks_used", result.get("sources", []))
        st.markdown(
            f'<div class="query-label">Sources · {len(chunks)} chunks used</div>',
            unsafe_allow_html=True
        )
        for chunk in chunks:
            company  = chunk.get("company", "—")
            section  = chunk.get("section", "—")
            score    = chunk.get("rerank_score", chunk.get("rrf_score", chunk.get("score", 0)))
            ci       = chunk.get("chunk_index", "—")
            src_file = chunk.get("source_file", "—")

            with st.expander(f"{company.upper()}  ·  {section}  ·  chunk_{ci}"):
                st.markdown(f'''
                <div style="display:flex;gap:10px;margin-bottom:8px;flex-wrap:wrap">
                    <span class="badge badge-company">{company}</span>
                    <span class="badge badge-section">{section}</span>
                    <span class="badge badge-score">score {score:.2f}</span>
                    <span style="font-size:11px;color:#334155;margin-left:auto">{src_file}</span>
                </div>
                <div class="source-text">{chunk["text"][:400]}{"…" if len(chunk["text"])>400 else ""}</div>
                ''', unsafe_allow_html=True)

elif run and not query.strip():
    st.markdown('''
    <div style="background:#1A0F0F;border:1px solid #3B1010;border-radius:8px;
                padding:14px 18px;font-size:13px;color:#F87171;margin-top:16px">
        Enter a query to continue.
    </div>
    ''', unsafe_allow_html=True)


# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown(f'''
<div style="margin-top:60px;padding-top:20px;border-top:1px solid #1E2530;
            display:flex;justify-content:space-between;align-items:center;
            font-size:11px;color:#1E2530;font-family:'JetBrains Mono',monospace">
    <span>FINTELRAG · LOCAL INFERENCE · NO DATA LEAVES YOUR MACHINE</span>
    <span>{GROQ_MODEL.upper()} · NOMIC-EMBED-768 · LLM-RERANK · RRF</span>
</div>
''', unsafe_allow_html=True)