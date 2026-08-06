# reranker.py — LLM-based relevance scoring via Groq.
#
# Design decision: replaced BAAI/bge-reranker-v2-m3 (CPU cross-encoder, 22s)
# with Groq LLM scoring (GPU-backed, 2-3s). Architecturally equivalent to
# Cohere's commercial Rerank API — same joint (query, chunk) relevance
# judgment, GPU inference, production-grade latency. The hybrid RRF retrieval
# already produces high-precision candidates, so LLM scoring over 8 chunks
# is sufficient without a heavyweight cross-encoder.

import json
from typing import List, Dict, Any

from config import GROQ_API_KEY, GROQ_MODEL, RERANKER_TOP_K


class Reranker:
    def __init__(self):
        # Groq client initialised once at startup — never per query.
        from groq import Groq
        self.client = Groq(api_key=GROQ_API_KEY)
        print("✅ Reranker ready (Groq LLM-based, GPU-backed)")

    def rerank(
        self,
        query: str,
        chunks: List[Dict[str, Any]],
        top_k: int = RERANKER_TOP_K
    ) -> List[Dict[str, Any]]:
        if not chunks:
            return []

        # Truncate chunk text to 300 chars — enough signal for relevance
        # scoring without inflating prompt size and Groq latency.
        chunk_list = "\n\n".join([
            f"[{i}] Company: {c.get('company','?').upper()} | Section: {c.get('section','?').upper()}\n{c['text'][:300]}"
            for i, c in enumerate(chunks)
        ])

        prompt = f"""You are a financial document relevance scorer.
Score each chunk for relevance to the query on a scale of 0.0 to 10.0.
Return ONLY a valid JSON array of floats, one score per chunk, in order.
No explanation. No markdown. No extra text. Just the JSON array.

Query: {query}

Chunks:
{chunk_list}

Scores (JSON array only):"""

        try:
            r = self.client.chat.completions.create(
                model=GROQ_MODEL,  # fast 8b model — scoring only, not reasoning
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=150
            )
            raw = r.choices[0].message.content.strip()

            # Strip accidental markdown fences if model adds them
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
            raw = raw.strip()

            scores = json.loads(raw)

            if not isinstance(scores, list) or len(scores) != len(chunks):
                raise ValueError(f"Score count mismatch: got {len(scores)}, expected {len(chunks)}")

            for chunk, score in zip(chunks, scores):
                chunk["rerank_score"] = float(score)

            ranked = sorted(chunks, key=lambda x: x["rerank_score"], reverse=True)
            return ranked[:top_k]

        except Exception as e:
            # Fallback: preserve RRF order — still better than random.
            # Logged so this is visible in terminal during debugging.
            print(f"⚠️  Reranker fallback (RRF order preserved): {e}")
            for i, chunk in enumerate(chunks):
                chunk["rerank_score"] = float(len(chunks) - i)
            return chunks[:top_k]


# ── Singleton ─────────────────────────────────────────────────────────────────
_reranker_instance: Reranker = None


def get_reranker() -> Reranker:
    # Lazy singleton — Groq client init is cheap but we avoid redundant
    # instantiation across Streamlit reruns.
    global _reranker_instance
    if _reranker_instance is None:
        _reranker_instance = Reranker()
    return _reranker_instance


if __name__ == "__main__":
    r = get_reranker()
    query  = "What was Palantir's AI revenue growth?"
    chunks = [
        {"text": "Palantir's US commercial revenue grew 55% YoY driven by AIP adoption.",
         "company": "palantir", "section": "mda"},
        {"text": "JP Morgan reported record net income of $58 billion in FY2024.",
         "company": "jpmorgan", "section": "financials"},
        {"text": "Palantir AI Platform revenue accelerated significantly in Q4 2024.",
         "company": "palantir", "section": "mda"},
    ]
    results = r.rerank(query, chunks, top_k=2)
    print(f"\nTop {len(results)} after reranking:")
    for i, c in enumerate(results):
        print(f"  {i+1}. [{c['company']} | {c['section']}] score={c['rerank_score']:.2f}")
        print(f"     {c['text'][:80]}")