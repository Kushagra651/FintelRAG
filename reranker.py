# reranker.py — Hybrid LLM + deterministic lexical/numeric/fiscal-year reranker.
#
# Fixes two critical 10-K retrieval failure modes:
# 1. Context recall collapse: expands snippet window from 300 -> 1200 chars and
#    preserves numeric/table lines past char 300 + selects top_k=5 chunks.
# 2. Rate-limit / offline resilience & tie-breaking: blends Groq joint relevance
#    scores with a deterministic lexical + fiscal-year + financial-table boost
#    (and falls back to the deterministic scorer when Groq is offline/throttled).

import json
import re
import time
from typing import Any, Dict, List, Optional

from config import GROQ_API_KEY, GROQ_MODEL, RERANKER_MAX_CHARS, RERANKER_TOP_K

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "between", "by", "compare",
    "did", "differ", "do", "does", "filing", "for", "from", "how", "in",
    "into", "is", "it", "its", "most", "of", "on", "or", "recent", "s",
    "that", "the", "their", "they", "this", "to", "was", "were", "what",
    "which", "with", "10", "k", "10-k", "annual", "report", "year", "fiscal",
}

_QUERY_EXPANSIONS = {
    "eps": ["earnings", "per", "share", "diluted", "basic"],
    "r&d": ["research", "development"],
    "ai": ["artificial", "intelligence", "aip"],
    "cyber": ["cybersecurity", "security", "incident"],
    "cloud": ["cloud", "aws", "azure", "gcp"],
    "margin": ["margin", "gross", "operating"],
}

_QUANT_QUERY_RE = re.compile(
    r"\b(revenue|sales|income|margin|eps|earnings|growth|percentage|percent|"
    r"charge|impairment|total|amount|billion|million|how\s+much|what\s+was)\b",
    re.IGNORECASE,
)

_RISK_QUERY_RE = re.compile(
    r"\b(risk|risks|antitrust|regulatory|cyber|cybersecurity|litigation|lawsuit|"
    r"macroeconomic|concentration|threat|exposure)\b",
    re.IGNORECASE,
)

_YEAR_TOKEN_RE = re.compile(r"\b(?:fy\s*)?(20\d{2})\b", re.IGNORECASE)
_NUMERIC_LINE_RE = re.compile(r"(\$[\d,]+|\b\d{1,3}(?:,\d{3})+|\b\d+\.\d+%?|\b\d+%)")


def extract_fiscal_years(text: str) -> List[str]:
    """Extract normalized 4-digit years (e.g. '2024', '2025') from query or chunk text."""
    return sorted(set(_YEAR_TOKEN_RE.findall(text or "")))


def _tokenize_content(text: str) -> List[str]:
    norm = re.sub(r"\bu\.s\.?", "us", (text or "").lower())
    raw_tokens = re.findall(r"[a-z0-9&]+", norm)
    return [t for t in raw_tokens if len(t) > 1 and t not in _STOPWORDS]


def extract_rerank_snippet(
    query: str,
    text: str,
    max_chars: int = RERANKER_MAX_CHARS,
) -> str:
    """Build a table- and number-preserving snippet up to max_chars without clipping figures past char 300."""
    if not text:
        return ""
    if len(text) <= max_chars:
        return text

    lines = text.splitlines()
    if len(lines) <= 1:
        # Single long unbroken paragraph: center window around highest query+numeric density
        q_tokens = set(_tokenize_content(query))
        best_pos, best_hits = 0, -1
        step = max(100, max_chars // 4)
        for start in range(0, max(1, len(text) - max_chars + 1), step):
            window = text[start: start + max_chars].lower()
            hits = sum(2 for qt in q_tokens if qt in window) + len(_NUMERIC_LINE_RE.findall(window))
            if hits > best_hits:
                best_hits = hits
                best_pos = start
        return text[best_pos: best_pos + max_chars]

    q_tokens = set(_tokenize_content(query))
    for qt in list(q_tokens):
        q_tokens.update(_QUERY_EXPANSIONS.get(qt, []))
    q_years = set(extract_fiscal_years(query))

    scored_lines = []
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        low = stripped.lower()
        score = 0.0
        # Always prioritize metadata header & financial table markers
        if idx == 0 and low.startswith("company:"):
            score += 100.0
        if low.startswith("[financial table"):
            score += 50.0
        # Query term matches
        line_tokens = set(_tokenize_content(low))
        overlap = len(q_tokens & line_tokens)
        score += overlap * 6.0
        # Fiscal year match
        if q_years and any(yr in low for yr in q_years):
            score += 8.0
        # Numeric / financial table rows (critical for figures past char 300)
        num_hits = len(_NUMERIC_LINE_RE.findall(stripped))
        if num_hits > 0:
            score += min(num_hits * 2.5, 10.0)
        if "|" in stripped:
            score += 2.0
        scored_lines.append((score, idx, stripped))

    # Select highest-priority lines first, then re-sort into original reading order
    scored_lines.sort(key=lambda x: (-x[0], x[1]))
    selected = []
    used_chars = 0
    for score, idx, stripped in scored_lines:
        cost = len(stripped) + (1 if selected else 0)
        if used_chars + cost <= max_chars:
            selected.append((idx, stripped))
            used_chars += cost
        elif not selected:
            selected.append((idx, stripped[:max_chars]))
            break

    selected.sort(key=lambda x: x[0])
    return "\n".join(line for _, line in selected)


def compute_hybrid_lexical_score(
    query: str,
    chunk: Dict[str, Any],
    rrf_rank: int = 0,
    total_chunks: int = 8,
) -> float:
    """Deterministic [0.0, 10.0] relevance score combining lexical overlap, fiscal-year match, and numeric/table signals."""
    text = chunk.get("text", "")
    low_text = text.lower()
    section = (chunk.get("section") or "").lower()
    company = (chunk.get("company") or "").lower()

    q_tokens = _tokenize_content(query)
    # Remove company token from content overlap so all same-company chunks compete on metric terms
    content_q_tokens = [t for t in q_tokens if t != company and not _YEAR_TOKEN_RE.fullmatch(t)]
    expanded_tokens = set(content_q_tokens)
    for t in content_q_tokens:
        expanded_tokens.update(_QUERY_EXPANSIONS.get(t, []))

    chunk_tokens = set(_tokenize_content(low_text))

    # 1. Lexical & phrase overlap (0.0 .. 5.0)
    if content_q_tokens:
        direct_hits = sum(1 for t in set(content_q_tokens) if t in chunk_tokens)
        direct_ratio = direct_hits / max(len(set(content_q_tokens)), 1)
    else:
        direct_ratio = 0.5

    exp_hits = len(expanded_tokens & chunk_tokens)
    exp_ratio = exp_hits / max(len(expanded_tokens), 1) if expanded_tokens else 0.0

    # Bigram exact-phrase bonus (e.g., "services revenue", "operating income", "gross margin")
    bigram_hits = 0
    for i in range(len(content_q_tokens) - 1):
        bg = f"{content_q_tokens[i]} {content_q_tokens[i + 1]}"
        if bg in low_text:
            bigram_hits += 1
    phrase_bonus = min(bigram_hits * 0.75, 1.5)

    lexical_component = min(5.0, (direct_ratio * 3.0) + (exp_ratio * 1.0) + phrase_bonus)

    # 2. Fiscal-year alignment boost (0.0 .. 2.2)
    q_years = extract_fiscal_years(query)
    year_component = 0.8  # neutral baseline when query doesn't specify a year
    if q_years:
        chunk_years = set(extract_fiscal_years(text))
        if chunk.get("fiscal_year"):
            chunk_years.update(extract_fiscal_years(str(chunk["fiscal_year"])))
        matched_years = set(q_years) & chunk_years
        if matched_years:
            year_component = 2.2
        elif chunk_years:
            # Chunk explicitly discusses other years but not the queried fiscal year
            year_component = 0.1
        else:
            year_component = 0.4

    # 3. Financial numeric / table signal (0.0 .. 1.6)
    is_quant = bool(_QUANT_QUERY_RE.search(query))
    num_matches = len(_NUMERIC_LINE_RE.findall(text))
    has_table_tag = "[financial table" in low_text
    if is_quant:
        if num_matches >= 3 or has_table_tag:
            numeric_component = 1.6
        elif num_matches >= 1:
            numeric_component = 1.0
        else:
            numeric_component = 0.1
    else:
        numeric_component = 0.8

    # 4. Section & RRF rank prior (0.0 .. 1.2)
    is_risk = bool(_RISK_QUERY_RE.search(query))
    section_bonus = 0.0
    if is_risk and section in {"risk_factors", "legal_proceedings", "cybersecurity"}:
        section_bonus = 0.6
    elif is_quant and section in {"financials", "mda"}:
        section_bonus = 0.5

    denom = max(total_chunks, 1)
    rrf_prior = 0.6 * ((denom - min(rrf_rank, denom - 1)) / denom)

    total = lexical_component + year_component + numeric_component + section_bonus + rrf_prior
    return round(max(0.1, min(10.0, total)), 4)


class Reranker:
    def __init__(self, api_key: Optional[str] = None, use_llm: bool = True):
        self.api_key = GROQ_API_KEY if api_key is None else api_key
        self.use_llm = use_llm and bool(self.api_key)
        self.client = None
        self._cooldown_until = 0.0
        if self.use_llm:
            try:
                from groq import Groq
                self.client = Groq(api_key=self.api_key)
                print("✅ Reranker ready (Groq LLM + Hybrid Lexical/Fiscal-Year Boost)")
            except Exception as e:
                print(f"⚠️  Groq client unavailable, using deterministic hybrid reranker: {e}")
                self.use_llm = False
        else:
            print("✅ Reranker ready (Deterministic Hybrid Lexical/Fiscal-Year mode)")

    def rerank(
        self,
        query: str,
        chunks: List[Dict[str, Any]],
        top_k: int = RERANKER_TOP_K,
    ) -> List[Dict[str, Any]]:
        if not chunks:
            return []

        # Shallow-copy chunk dicts so callers' input lists aren't unexpectedly mutated across runs
        scored_chunks = [dict(c) for c in chunks]
        total_n = len(scored_chunks)

        # Always compute fast deterministic hybrid lexical + numeric/fiscal-year score first
        for rank_idx, chunk in enumerate(scored_chunks):
            chunk["lexical_score"] = compute_hybrid_lexical_score(
                query=query,
                chunk=chunk,
                rrf_rank=rank_idx,
                total_chunks=total_n,
            )

        if not self.use_llm or self.client is None or time.time() < self._cooldown_until:
            for chunk in scored_chunks:
                chunk["rerank_score"] = chunk["lexical_score"]
            scored_chunks.sort(key=lambda x: x["rerank_score"], reverse=True)
            return scored_chunks[:top_k]

        # Build 1200-char table/number-preserving snippets (fixes 300-char truncation recall collapse)
        chunk_list = "\n\n".join([
            (
                f"[{i}] Company: {c.get('company', '?').upper()} | "
                f"Section: {c.get('section', '?').upper()}\n"
                f"{extract_rerank_snippet(query, c.get('text', ''), max_chars=RERANKER_MAX_CHARS)}"
            )
            for i, c in enumerate(scored_chunks)
        ])

        prompt = f"""You are a financial document relevance scorer for SEC 10-K filings.
Score each chunk for relevance to the query on a scale of 0.0 to 10.0.
Prioritize chunks that contain exact financial figures, tables, and the exact fiscal year asked in the query.
Return ONLY a valid JSON array of {total_n} floats, one score per chunk, in order.
No explanation. No markdown. Just the JSON array.

Query: {query}

Chunks:
{chunk_list}

Scores (JSON array only):"""

        try:
            r = self.client.chat.completions.create(
                model=GROQ_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=160,
            )
            raw = r.choices[0].message.content.strip()

            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
            raw = raw.strip()

            # Extract JSON array robustly even if surrounded by stray text
            arr_match = re.search(r"\[[\s\S]*\]", raw)
            if arr_match:
                raw = arr_match.group(0)

            llm_scores = json.loads(raw)

            if not isinstance(llm_scores, list) or len(llm_scores) != total_n:
                raise ValueError(
                    f"Score count mismatch: got {len(llm_scores) if isinstance(llm_scores, list) else type(llm_scores)}, expected {total_n}"
                )

            # Blend 75% LLM joint score + 25% deterministic lexical/fiscal-year/numeric score
            for chunk, llm_s in zip(scored_chunks, llm_scores):
                clamped_llm = max(0.0, min(10.0, float(llm_s)))
                chunk["llm_rerank_score"] = clamped_llm
                chunk["rerank_score"] = round(
                    0.75 * clamped_llm + 0.25 * chunk["lexical_score"],
                    4,
                )

            scored_chunks.sort(key=lambda x: x["rerank_score"], reverse=True)
            return scored_chunks[:top_k]

        except Exception as e:
            if "429" in str(e) or "rate" in str(e).lower():
                self._cooldown_until = time.time() + 45.0
            print(f"⚠️  Reranker LLM fallback (using Hybrid Lexical + Fiscal-Year Boost): {e}")
            for chunk in scored_chunks:
                chunk["rerank_score"] = chunk["lexical_score"]
            scored_chunks.sort(key=lambda x: x["rerank_score"], reverse=True)
            return scored_chunks[:top_k]


# ── Singleton ─────────────────────────────────────────────────────────────────
_reranker_instance: Optional[Reranker] = None


def get_reranker() -> Reranker:
    global _reranker_instance
    if _reranker_instance is None:
        _reranker_instance = Reranker()
    return _reranker_instance


if __name__ == "__main__":
    r = get_reranker()
    query = "What was Palantir's US commercial revenue growth in FY2025?"
    chunks = [
        {
            "text": "Palantir's US commercial revenue increased $777.3 million, or 60%, in FY2025 driven by AIP adoption.",
            "company": "palantir",
            "section": "mda",
        },
        {
            "text": "JP Morgan reported net revenue in FY2023.",
            "company": "jpmorgan",
            "section": "financials",
        },
    ]
    results = r.rerank(query, chunks, top_k=2)
    for i, c in enumerate(results, 1):
        print(f"  {i}. [{c['company']} | {c['section']}] score={c['rerank_score']:.2f}")
