# query_decomposition.py — query routing and decomposition layer.
#
# Design: regex pre-detection eliminates LLM call for ~70% of queries.
# LLM called only for multi-company or ambiguous queries.
# 70b model reserved exclusively for comparative synthesis.

import json
import re
from typing import Any, Dict, List, Optional

import ollama

from config import COMPANY_LIST, GROQ_API_KEY, GROQ_MODEL, GROQ_SYNTHESIS_MODEL, LLM_MODEL


# Compiled once at module load — zero recompilation cost per query.
_COMPANY_PATTERNS: Dict[str, re.Pattern] = {
    "palantir":  re.compile(r"\b(palantir|pltr)\b",          re.IGNORECASE),
    "google":    re.compile(r"\b(google|googl|alphabet)\b",   re.IGNORECASE),
    "microsoft": re.compile(r"\b(microsoft|msft)\b",          re.IGNORECASE),
    "apple":     re.compile(r"\b(apple|aapl)\b",              re.IGNORECASE),
    "jpmorgan":  re.compile(r"\b(jp\s*morgan|jpm|jpmorgan)\b", re.IGNORECASE),
}


class QueryDecomposer:
    def __init__(self, llm_model: str = LLM_MODEL, use_groq: bool = False):
        self.llm_model = llm_model
        self.use_groq  = use_groq

    # ── LLM dispatch ──────────────────────────────────────────────────────────

    def _call_llm(self, prompt: str, model: str = None) -> str:
        # model param allows per-call override — synthesis uses 70b,
        # decomposition uses 8b (speed matters more than reasoning here).
        if self.use_groq:
            from groq import Groq
            client = Groq(api_key=GROQ_API_KEY)
            r = client.chat.completions.create(
                model=model or GROQ_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=400
            )
            return r.choices[0].message.content.strip()
        else:
            r = ollama.generate(
                model=self.llm_model,
                prompt=prompt,
                options={"temperature": 0.0, "num_predict": 400}
            )
            return r['response'].strip()

    # ── Regex pre-detection ───────────────────────────────────────────────────

    def _detect_companies(self, query: str) -> List[str]:
        # Microsecond detection — handles ~70% of real queries without LLM.
        return [c for c, p in _COMPANY_PATTERNS.items() if p.search(query)]

    # ── Main entry point ──────────────────────────────────────────────────────

    def decompose_query(self, query: str) -> Dict[str, Any]:
        detected = self._detect_companies(query)

        if len(detected) == 1:
            # Single company confirmed by regex — skip LLM entirely.
            # Saves 3-5s and eliminates company:null misdetection.
            return {
                "needs_decomposition": False,
                "is_comparative":      False,
                "sub_queries": [{
                    "sub_query": query,
                    "company":   detected[0],
                    "section":   None,
                    "reasoning": "regex single-company detection"
                }]
            }

        if len(detected) >= 2:
            # Multiple companies confirmed — LLM decomposes into per-company
            # sub-queries, but detected list is passed as a hard constraint
            # so LLM can't hallucinate a company not in the query.
            return self._llm_decompose(query, detected)

        # No company name found — full LLM decomposition for general queries.
        return self._llm_decompose(query, [])

    # ── LLM decomposition ─────────────────────────────────────────────────────

    def _llm_decompose(self, query: str, detected: List[str]) -> Dict[str, Any]:
        company_hint = (
            f"Companies confirmed in query: {detected}. "
            f"Generate exactly one sub-query per company."
            if detected else ""
        )

        prompt = f"""You are a query router for a financial document RAG system.
Knowledge base: 10-K filings for {', '.join(COMPANY_LIST)}.

{company_hint}

RULES:
1. ONE company → return 1 sub-query tagged with that company.
2. N companies compared → return N sub-queries, one per company only. No synthesis sub-query.
3. company must be one of {COMPANY_LIST} or null.
4. Never repeat the original question verbatim as a sub-query.

Question: "{query}"

Respond ONLY with valid JSON:
{{
  "needs_decomposition": true/false,
  "is_comparative": true/false,
  "sub_queries": [
    {{
      "sub_query": "focused company-specific question",
      "company": "palantir"|"google"|"microsoft"|"apple"|"jpmorgan"|null,
      "section": "mda"|"risk_factors"|"financials"|"business"|null,
      "reasoning": "one line"
    }}
  ]
}}"""

        try:
            text = self._call_llm(prompt)

            # Strip markdown fences if model wraps output
            if text.startswith("```"):
                text = text.split("```")[1]
                if text.startswith("json"):
                    text = text[4:]
            result = json.loads(text.strip())

            # Guard 1: strip hallucinated synthesis branch
            if result.get("is_comparative"):
                result["sub_queries"] = [
                    sq for sq in result["sub_queries"]
                    if sq.get("company") in COMPANY_LIST
                ]

            # Guard 2: enforce detected companies — LLM can't introduce new ones
            if detected:
                result["sub_queries"] = [
                    sq for sq in result["sub_queries"]
                    if sq.get("company") in detected
                ]
                # Fallback: guards wiped everything — rebuild from detected list
                if not result["sub_queries"]:
                    result["sub_queries"] = [
                        {
                            "sub_query": query,
                            "company":   c,
                            "section":   None,
                            "reasoning": "guard fallback"
                        }
                        for c in detected
                    ]

            return result

        except Exception as e:
            print(f"⚠️  Decomposition fallback: {e}")
            return {
                "needs_decomposition": False,
                "is_comparative":      False,
                "sub_queries": [{
                    "sub_query": query,
                    "company":   detected[0] if detected else None,
                    "section":   None,
                    "reasoning": "exception fallback"
                }]
            }

    # ── Routing ───────────────────────────────────────────────────────────────

    def route_to_company(self, sub_query: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        company = sub_query.get("company")
        if not company or company not in COMPANY_LIST:
            return None
        # Section filter deliberately omitted — LLM section prediction is
        # unreliable and causes recall drops when it predicts the wrong section.
        # Reranker handles section selection from the retrieved candidates.
        return {"company": company}

    # ── Synthesis ─────────────────────────────────────────────────────────────

    def synthesize_answers(
        self,
        original_query: str,
        sub_results: List[Dict[str, Any]]
    ) -> str:
        context_parts = [
            f"[{r.get('company', 'general')}]: {r['sub_query']}\n{r['answer']}"
            for r in sub_results
        ]

        prompt = f"""You are a senior financial analyst. Synthesize the company-specific answers below into a single coherent response.

RULES:
- Answer ONLY from the information provided below.
- Structure company-by-company, then a one-line comparative summary.
- Every factual claim MUST end with [company | section | chunk_index].
- If a figure is not stated, write "not stated in filing."
- Maximum 250 words.

Question: "{original_query}"

{"---".join(context_parts)}

Synthesis:"""

        try:
            # 70b used here only — synthesis requires cross-company reasoning
            # that 8b models handle poorly, causing comparison hallucinations.
            return self._call_llm(prompt, model=GROQ_SYNTHESIS_MODEL if self.use_groq else None)
        except Exception:
            return "\n\n".join(r['answer'] for r in sub_results)