import re
import time
import gradio as gr
import spaces
from fastapi import FastAPI
from pydantic import BaseModel

from config import COMPANY_LIST, GROQ_MODEL, GROQ_SYNTHESIS_MODEL, RERANKER_TOP_K
from retrieval import RAGRetrieval

CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

body, .gradio-container {
    background: #0A0C10 !important;
    color: #E2E8F0 !important;
    font-family: 'Inter', sans-serif !important;
}
.hero-box {
    padding: 28px 0 22px 0;
    border-bottom: 1px solid #1E2530;
    margin-bottom: 20px;
}
.hero-eyebrow {
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    color: #38BDF8;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    margin-bottom: 8px;
}
.hero-title {
    font-size: 30px;
    font-weight: 300;
    color: #F1F5F9;
    line-height: 1.2;
    margin-bottom: 8px;
}
.hero-title strong { font-weight: 600; color: #FFFFFF; }
.hero-desc { font-size: 14px; color: #64748B; max-width: 640px; line-height: 1.6; }
.stat-row { display: flex; gap: 12px; margin-top: 18px; flex-wrap: wrap; }
.stat-pill {
    background: #111827;
    border: 1px solid #1E2530;
    border-radius: 6px;
    padding: 10px 16px;
    min-width: 120px;
}
.stat-pill-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 16px;
    font-weight: 500;
    color: #38BDF8;
}
.stat-pill-label { font-size: 11px; color: #475569; }
.answer-block {
    background: #111827;
    border: 1px solid #1E2530;
    border-left: 3px solid #38BDF8;
    border-radius: 8px;
    padding: 20px 24px;
    font-size: 14px;
    line-height: 1.75;
    color: #CBD5E1;
}
.answer-header {
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 0.14em;
    color: #38BDF8;
    text-transform: uppercase;
    margin-bottom: 10px;
    font-family: 'JetBrains Mono', monospace;
}
.citation-badge {
    display: inline-block;
    background: rgba(56,189,248,0.10);
    border: 1px solid rgba(56,189,248,0.25);
    border-radius: 4px;
    padding: 1px 6px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 10px;
    color: #38BDF8;
    margin: 0 2px;
}
"""

_rag = None


def get_rag() -> RAGRetrieval:
    global _rag
    if _rag is None:
        _rag = RAGRetrieval(use_groq=True)
    return _rag


def format_citations(text: str) -> str:
    return re.sub(
        r"\[([^\[\]]+\|[^\[\]]+)\]",
        r'<span class="citation-badge">\1</span>',
        text,
    )


@spaces.GPU
def _gpu_noop():
    return None


def run_query(query: str):
    if not query or not query.strip():
        return "<div class='answer-block'>Enter a question about the indexed SEC 10-K filings.</div>", ""

    try:
        rag = get_rag()
        result = rag.query(query.strip())
    except Exception as exc:
        return (
            f"<div class='answer-block' style='border-left-color:#EF4444;'>"
            f"<div class='answer-header' style='color:#EF4444;'>Runtime Error</div>"
            f"<div>{type(exc).__name__}: {exc}</div>"
            f"</div>",
            "",
        )
    answer = format_citations(result.get("answer", "No answer generated."))
    model_used = result.get("model_used", GROQ_MODEL)
    grounding = result.get("citation_grounding_rate", 1.0)

    answer_html = (
        f"<div class='answer-block'>"
        f"<div class='answer-header'>Verified Analysis · {model_used} · Grounding {grounding:.0%}</div>"
        f"<div>{answer}</div>"
        f"</div>"
    )

    chunks = result.get("chunks_used", [])
    if not chunks:
        sources_md = "_No source chunks returned._"
    else:
        lines = []
        for i, c in enumerate(chunks, 1):
            comp = c.get("company", "unknown").upper()
            sec = c.get("section", "unknown")
            idx = c.get("chunk_index", "?")
            score = c.get("rerank_score", c.get("score", 0.0))
            snippet = c.get("text", "")[:500].replace("\n", " ")
            lines.append(f"**{i}. [{comp} | {sec} | chunk_{idx}]** (score: `{score:.3f}`)\n> {snippet}...")
        sources_md = "\n\n".join(lines)

    return answer_html, sources_md


theme = gr.themes.Base(
    primary_hue="sky",
    neutral_hue="slate",
).set(
    body_background_fill="#0A0C10",
    body_text_color="#E2E8F0",
    block_background_fill="#111827",
    block_border_color="#1E2530",
    block_label_text_color="#64748B",
    input_background_fill="#111827",
    input_border_color="#1E2530",
    button_primary_background_fill="#38BDF8",
    button_primary_background_fill_hover="#7DD3FC",
    button_primary_text_color="#0A0C10",
)

with gr.Blocks(css=CUSTOM_CSS, theme=theme, title="FintelRAG") as demo:
    gr.HTML(
        f"""
        <div class="hero-box">
            <div class="hero-eyebrow">FintelRAG · SEC 10-K Intelligence</div>
            <div class="hero-title">Financial Document <strong>Intelligence</strong></div>
            <div class="hero-desc">
                Hybrid BM25 + dense RRF retrieval, table-aware reranking, and deterministic citation grounding across SEC 10-K filings.
            </div>
            <div class="stat-row">
                <div class="stat-pill"><div class="stat-pill-value">{len(COMPANY_LIST)}</div><div class="stat-pill-label">Indexed Filings</div></div>
                <div class="stat-pill"><div class="stat-pill-value">7,792</div><div class="stat-pill-label">Chunks</div></div>
                <div class="stat-pill"><div class="stat-pill-value">Top {RERANKER_TOP_K}</div><div class="stat-pill-label">Reranked Context</div></div>
                <div class="stat-pill"><div class="stat-pill-value">{GROQ_SYNTHESIS_MODEL.split('/')[-1]}</div><div class="stat-pill-label">Synthesis LLM</div></div>
            </div>
        </div>
        """
    )

    query_input = gr.Textbox(
        label="Ask a question about the 10-K filings",
        placeholder="e.g., What was Palantir's commercial revenue in FY2025, or compare Microsoft and Alphabet cloud growth?",
        lines=2,
    )
    submit_btn = gr.Button("Analyze Filings", variant="primary")

    gr.Examples(
        examples=[
            ["What was Palantir's total revenue and commercial revenue in FY2025?"],
            ["What are the key AI and cybersecurity risk factors disclosed by Microsoft?"],
            ["Compare Apple's and Amazon's cash and cash equivalents."],
        ],
        inputs=query_input,
    )

    answer_out = gr.HTML()
    with gr.Accordion("Retrieved & Reranked Source Chunks", open=False):
        sources_out = gr.Markdown()

    submit_btn.click(fn=run_query, inputs=query_input, outputs=[answer_out, sources_out])
    query_input.submit(fn=run_query, inputs=query_input, outputs=[answer_out, sources_out])


if __name__ == "__main__":
    from typing import Any, Dict, Optional
    from fastapi.responses import JSONResponse

    api = FastAPI(title="FintelRAG API")

    class QueryRequest(BaseModel):
        query: str
        use_decomposition: bool = True
        filters: Optional[Dict[str, Any]] = None
        top_k: Optional[int] = None

    @api.get("/health")
    def health():
        try:
            rag = get_rag()
            return {"status": "ok", "stats": rag.qdrant.get_stats()}
        except Exception as exc:
            return JSONResponse(status_code=500, content={"status": "error", "error": f"{type(exc).__name__}: {exc}"})

    @api.post("/api/query")
    def api_query(req: QueryRequest):
        try:
            rag = get_rag()
            q = req.query.strip()
            if req.use_decomposition:
                return rag.query_with_decomposition(question=q, top_k=req.top_k)
            return rag.query(question=q, filters=req.filters, top_k=req.top_k)
        except Exception as exc:
            import traceback
            return JSONResponse(
                status_code=500,
                content={"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()},
            )

    app = gr.mount_gradio_app(api, demo, path="/")
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=7860)
