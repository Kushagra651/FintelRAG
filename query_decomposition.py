# query_decomposition.py — dynamic query routing and decomposition layer.
#
# Design: dynamic regex pre-detection from COMPANY_LIST + DATA_DIR folders
# eliminates LLM call for single-company queries (~70%+ of traffic).
# LLM called only for multi-company or ambiguous queries.
# 70b model reserved exclusively for comparative synthesis.

import json
import re
import urllib.request
from typing import Any, Dict, List, Optional

import ollama

from config import (
    COMPANY_ALIASES,
    COMPANY_LIST,
    DATA_DIR,
    GEMINI_API_KEY,
    GEMINI_JUDGE_MODEL,
    GROQ_API_KEY,
    GROQ_MODEL,
    GROQ_SYNTHESIS_MODEL,
    LLM_MODEL,
    discover_companies,
)


def _alias_to_regex_fragment(alias: str) -> str:
    """Convert an alias such as 'jp morgan' or 'meta_platforms' into a flexible regex token."""
    tokens = [re.escape(part) for part in re.split(r"[\s_\-]+", alias.strip()) if part]
    if not tokens:
        return ""
    return r"[\s_\-]*".join(tokens)


def build_company_patterns(
    companies: Optional[List[str]] = None,
    data_dir: str = DATA_DIR,
    extra_aliases: Optional[Dict[str, List[str]]] = None,
    include_defaults: bool = True,
) -> Dict[str, re.Pattern]:
    """Dynamically build compiled word-boundary regexes from COMPANY_LIST + data_dir folders."""
    discovered = discover_companies(data_dir=data_dir, include_defaults=include_defaults)
    active_companies: List[str] = []
    seen = set()
    for c in (list(companies) if companies is not None else []) + discovered:
        norm = c.strip().lower()
        if norm and norm not in seen:
            active_companies.append(norm)
            seen.add(norm)

    alias_lookup = {k.lower(): list(v) for k, v in COMPANY_ALIASES.items()}
    if extra_aliases:
        for k, vals in extra_aliases.items():
            alias_lookup.setdefault(k.lower(), []).extend(vals)

    patterns: Dict[str, re.Pattern] = {}
    for company in active_companies:
        raw_aliases = [company] + alias_lookup.get(company, [])
        # Also allow space-separated form for multi-word folder names (e.g. "goldman_sachs")
        spaced = re.sub(r"[_\-]+", " ", company).strip()
        if spaced and spaced not in raw_aliases:
            raw_aliases.append(spaced)

        dedup_fragments: List[str] = []
        seen_frag = set()
        # Longer aliases first so "jpmorgan chase" matches before "jpmorgan"
        for alias in sorted(set(a.lower() for a in raw_aliases if a.strip()), key=len, reverse=True):
            frag = _alias_to_regex_fragment(alias)
            if frag and frag not in seen_frag:
                dedup_fragments.append(frag)
                seen_frag.add(frag)

        if dedup_fragments:
            # Allow optional possessive ('s / ’s) seamlessly via trailing word boundary
            joined = "|".join(dedup_fragments)
            patterns[company] = re.compile(rf"\b(?:{joined})\b", re.IGNORECASE)

    return patterns


# Module-level compiled pattern map (auto-includes Amazon + all data/ folders)
_COMPANY_PATTERNS: Dict[str, re.Pattern] = build_company_patterns()


class QueryDecomposer:
    def __init__(
        self,
        llm_model: str = LLM_MODEL,
        use_groq: bool = False,
        data_dir: str = DATA_DIR,
        companies: Optional[List[str]] = None,
    ):
        self.llm_model = llm_model
        self.use_groq = use_groq
        self.data_dir = data_dir
        include_defaults = (data_dir == DATA_DIR and companies is None)
        self.company_patterns = build_company_patterns(
            companies=companies,
            data_dir=data_dir,
            include_defaults=include_defaults,
        )
        self.companies = list(self.company_patterns.keys())

    def refresh_companies(self) -> List[str]:
        """Re-scan data_dir so newly added company folders become routable immediately."""
        include_defaults = (self.data_dir == DATA_DIR)
        self.company_patterns = build_company_patterns(
            data_dir=self.data_dir,
            include_defaults=include_defaults,
        )
        self.companies = list(self.company_patterns.keys())
        return self.companies

    # ── LLM dispatch ──────────────────────────────────────────────────────────

    def _call_llm(self, prompt: str, model: str = None) -> str:
        if self.use_groq:
            from groq import Groq
            client = Groq(api_key=GROQ_API_KEY)
            try:
                r = client.chat.completions.create(
                    model=model or GROQ_MODEL,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.0,
                    max_tokens=450,
                )
                return r.choices[0].message.content.strip()
            except Exception as e:
                if GEMINI_API_KEY:
                    url = (
                        f"https://generativelanguage.googleapis.com/v1beta/models/"
                        f"{GEMINI_JUDGE_MODEL}:generateContent?key={GEMINI_API_KEY}"
                    )
                    payload = json.dumps({
                        "contents": [{"parts": [{"text": prompt}]}],
                        "generationConfig": {"temperature": 0.0, "maxOutputTokens": 900},
                    }).encode("utf-8")
                    req = urllib.request.Request(
                        url,
                        data=payload,
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=45) as resp:
                        body = json.loads(resp.read().decode("utf-8"))
                    candidates = body.get("candidates") or []
                    if candidates:
                        parts = candidates[0].get("content", {}).get("parts", [])
                        return "".join(p.get("text", "") for p in parts).strip()
                raise e
        else:
            r = ollama.generate(
                model=self.llm_model,
                prompt=prompt,
                options={"temperature": 0.0, "num_predict": 450},
            )
            return r["response"].strip()

    # ── Dynamic regex pre-detection ───────────────────────────────────────────

    def _detect_companies(self, query: str) -> List[str]:
        """Detect mentioned companies in query order using dynamic alias/folder regexes."""
        matches = []
        for company, pattern in self.company_patterns.items():
            m = pattern.search(query)
            if m:
                matches.append((m.start(), company))
        matches.sort(key=lambda x: x[0])
        return [company for _, company in matches]

    # ── Main entry point ──────────────────────────────────────────────────────

    def decompose_query(self, query: str) -> Dict[str, Any]:
        detected = self._detect_companies(query)

        if len(detected) == 1:
            return {
                "needs_decomposition": False,
                "is_comparative":      False,
                "sub_queries": [{
                    "sub_query": query,
                    "company":   detected[0],
                    "section":   None,
                    "reasoning": "regex single-company detection",
                }],
            }

        if len(detected) >= 2:
            return self._llm_decompose(query, detected)

        return self._llm_decompose(query, [])

    # ── LLM decomposition ─────────────────────────────────────────────────────

    @staticmethod
    def _deterministic_multi_company_fallback(
        query: str,
        detected: List[str],
        reason: str = "deterministic multi-company fallback",
    ) -> Dict[str, Any]:
        return {
            "needs_decomposition": True,
            "is_comparative":      True,
            "sub_queries": [
                {
                    "sub_query": f"For {c.capitalize()}: {query}",
                    "company":   c,
                    "section":   None,
                    "reasoning": reason,
                }
                for c in detected
            ],
        }

    def _llm_decompose(self, query: str, detected: List[str]) -> Dict[str, Any]:
        active_companies = self.companies or COMPANY_LIST
        company_enum = "|".join(f'"{c}"' for c in active_companies) + "|null"
        company_hint = (
            f"Companies confirmed in query: {detected}. "
            f"Generate exactly one sub-query per company."
            if detected else ""
        )

        prompt = f"""You are a query router for a financial document RAG system.
Knowledge base: 10-K filings for {', '.join(active_companies)}.

{company_hint}

RULES:
1. ONE company → return 1 sub-query tagged with that company.
2. N companies compared → return N sub-queries, one per company only. No synthesis sub-query.
3. company must be one of {active_companies} or null.
4. Make each sub-query specific to its target company while preserving every financial metric and fiscal period asked.

Question: "{query}"

Respond ONLY with valid JSON:
{{
  "needs_decomposition": true,
  "is_comparative": true,
  "sub_queries": [
    {{
      "sub_query": "focused company-specific question",
      "company": {company_enum},
      "section": "mda"|"risk_factors"|"financials"|"business"|null,
      "reasoning": "one line"
    }}
  ]
}}"""

        try:
            text = self._call_llm(prompt)

            if text.startswith("```"):
                text = text.split("```")[1]
                if text.startswith("json"):
                    text = text[4:]
            result = json.loads(text.strip())

            # Guard 1: strip hallucinated synthesis branch
            if result.get("is_comparative"):
                result["sub_queries"] = [
                    sq for sq in result.get("sub_queries", [])
                    if sq.get("company") in active_companies
                ]

            # Guard 2: enforce detected companies — ensure 1 branch per detected company
            if detected:
                filtered = [
                    sq for sq in result.get("sub_queries", [])
                    if sq.get("company") in detected
                ]
                covered = {sq.get("company") for sq in filtered}
                for missing_c in detected:
                    if missing_c not in covered:
                        filtered.append({
                            "sub_query": f"For {missing_c.capitalize()}: {query}",
                            "company":   missing_c,
                            "section":   None,
                            "reasoning": "guard completion",
                        })
                result["sub_queries"] = filtered
                if len(detected) >= 2:
                    result["needs_decomposition"] = True
                    result["is_comparative"] = True

            if not result.get("sub_queries"):
                if len(detected) >= 2:
                    return self._deterministic_multi_company_fallback(query, detected, "guard fallback")
                return {
                    "needs_decomposition": False,
                    "is_comparative":      False,
                    "sub_queries": [{
                        "sub_query": query,
                        "company":   detected[0] if detected else None,
                        "section":   None,
                        "reasoning": "empty-result fallback",
                    }],
                }

            return result

        except Exception as e:
            print(f"⚠️  Decomposition fallback: {e}")
            if len(detected) >= 2:
                return self._deterministic_multi_company_fallback(query, detected, "exception fallback")
            return {
                "needs_decomposition": False,
                "is_comparative":      False,
                "sub_queries": [{
                    "sub_query": query,
                    "company":   detected[0] if detected else None,
                    "section":   None,
                    "reasoning": "exception fallback",
                }],
            }

    # ── Routing ───────────────────────────────────────────────────────────────

    def route_to_company(self, sub_query: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        company = (sub_query.get("company") or "").strip().lower()
        valid = set(self.companies) | set(COMPANY_LIST)
        if not company or company not in valid:
            return None
        return {"company": company}

    # ── Synthesis ─────────────────────────────────────────────────────────────

    def synthesize_answers(
        self,
        original_query: str,
        sub_results: List[Dict[str, Any]],
    ) -> str:
        context_parts = [
            f"[{r.get('company', 'general')}]: {r['sub_query']}\n{r['answer']}"
            for r in sub_results
        ]

        prompt = f"""You are a senior financial analyst. Synthesize the company-specific answers below into a single coherent comparative response.

RULES:
- Answer ONLY from the information provided below.
- Structure company-by-company, then a concise comparative takeaway.
- Preserve exact inline citations from the company answers using concrete tags like [microsoft | mda | chunk_42] or [google | financials | chunk_118].
- NEVER write literal placeholder tags like [company | section | chunk_index].
- If a figure is not stated for a company, write "not stated in filing."
- Maximum 250 words.

Question: "{original_query}"

{"---".join(context_parts)}

Synthesis:"""

        try:
            return self._call_llm(
                prompt,
                model=GROQ_SYNTHESIS_MODEL if self.use_groq else None,
            )
        except Exception:
            return "\n\n".join(r["answer"] for r in sub_results)
