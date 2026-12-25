# retrieval.py — core RAG orchestration layer with deterministic citation grounding.
#
# Pipeline: dynamic regex detection -> parallel hybrid search -> hybrid LLM+lexical reranking ->
#           citation-enforced generation -> deterministic post-generation citation validation.

import json
import pickle
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple

import ollama

from config import (
    BM25_CORPUS_PATH,
    GEMINI_API_KEY,
    GEMINI_JUDGE_MODEL,
    GROQ_API_KEY,
    GROQ_MODEL,
    LLM_MODEL,
    RERANKER_TOP_K,
    RETRIEVAL_TOP_K,
)
from embeddings import EmbeddingGenerator
from qdrant_manager import QdrantManager
from query_decomposition import QueryDecomposer
from reranker import get_reranker

_PLACEHOLDER_COMPANIES = {"company", "company_name", "firm", "ticker", "?", "none", "null", "unknown"}
_PLACEHOLDER_SECTIONS = {"section", "section_name", "item", "?", "none", "null", "unknown"}
_RAW_PIPE_TAG_RE = re.compile(r"\[([^\[\]]+?\|[^\[\]]+?\|[^\[\]]+?)\]")
_CHUNK_NUM_RE = re.compile(r"^(?:chunk[_\-\s]*)?(\d+)$", re.IGNORECASE)
_ABSTENTION_RE = re.compile(
    r"\b(insufficient\s+context|not\s+stated\s+in\s+filing|no\s+relevant\s+information)\b",
    re.IGNORECASE,
)


def parse_citations(answer: str) -> List[Dict[str, Any]]:
    """Parse syntactically valid [company | section | chunk_N] tags, rejecting literal placeholders."""
    pattern = r"\[([a-z0-9_\-]+)\s*\|\s*([a-z0-9_\-]+)\s*\|\s*chunk_(\d+)\]"
    parsed: List[Dict[str, Any]] = []
    for m in re.finditer(pattern, answer or "", re.IGNORECASE):
        comp = m.group(1).strip().lower()
        sect = m.group(2).strip().lower()
        if comp in _PLACEHOLDER_COMPANIES or sect in _PLACEHOLDER_SECTIONS:
            continue
        parsed.append({
            "company":     comp,
            "section":     sect,
            "chunk_index": int(m.group(3)),
        })
    return parsed


def validate_and_ground_citations(
    answer: str,
    chunks_used: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Deterministically verify every [company | section | chunk_N] citation against chunks_used.

    - Rejects and strips literal prompt placeholders such as [company | section | chunk_216]
      or [company | section | chunk_index].
    - Rejects and strips phantom chunk IDs or wrong-company citations not in chunks_used.
    - Normalizes minor section prefixes (e.g. [microsoft | item_7_mda | chunk_42] ->
      [microsoft | mda | chunk_42]) ONLY when (company, chunk_index) matches chunks_used
      and the canonical section is a substring match.
    """
    if not answer:
        return {
            "cleaned_answer":          "",
            "verified_citations":      [],
            "rejected_citations":      [],
            "total_citations":         0,
            "citation_grounding_rate": 0.0,
        }

    # Build lookup structures over chunks_used
    exact_triples: set[Tuple[str, str, int]] = set()
    by_company_chunk: Dict[Tuple[str, int], List[str]] = {}
    for ch in chunks_used or []:
        comp = str(ch.get("company", "")).strip().lower()
        sect = str(ch.get("section", "")).strip().lower()
        raw_idx = ch.get("chunk_index", ch.get("chunk_id"))
        try:
            cidx = int(raw_idx)
        except (TypeError, ValueError):
            continue
        if comp and sect:
            exact_triples.add((comp, sect, cidx))
            by_company_chunk.setdefault((comp, cidx), []).append(sect)

    verified_citations: List[Dict[str, Any]] = []
    seen_verified: set[Tuple[str, str, int]] = set()
    rejected_citations: List[str] = []
    total_citations = 0
    grounded_occurrences = 0

    def _replace_match(match: re.Match) -> str:
        nonlocal total_citations, grounded_occurrences
        full_tag = match.group(0)
        parts = [p.strip() for p in match.group(1).split("|")]
        if len(parts) != 3:
            total_citations += 1
            rejected_citations.append(full_tag)
            return ""

        total_citations += 1
        raw_comp = parts[0].lower()
        raw_sect = parts[1].lower()
        raw_chunk = parts[2].lower()

        # 1. Reject literal placeholders immediately
        if raw_comp in _PLACEHOLDER_COMPANIES or raw_sect in _PLACEHOLDER_SECTIONS:
            rejected_citations.append(full_tag)
            return ""

        m_num = _CHUNK_NUM_RE.match(raw_chunk)
        if not m_num:
            rejected_citations.append(full_tag)
            return ""

        cidx = int(m_num.group(1))

        # 2. Exact (company, section, chunk_index) grounding check
        resolved_sect: Optional[str] = None
        if (raw_comp, raw_sect, cidx) in exact_triples:
            resolved_sect = raw_sect
        else:
            # Allow normalized section prefix (e.g. item_7_mda -> mda) if company & chunk_index match
            candidate_sects = by_company_chunk.get((raw_comp, cidx), [])
            for cs in candidate_sects:
                if cs in raw_sect or raw_sect in cs:
                    resolved_sect = cs
                    break

        if resolved_sect is None:
            rejected_citations.append(full_tag)
            return ""

        grounded_occurrences += 1
        triple = (raw_comp, resolved_sect, cidx)
        if triple not in seen_verified:
            seen_verified.add(triple)
            verified_citations.append({
                "company":     raw_comp,
                "section":     resolved_sect,
                "chunk_index": cidx,
            })
        return f"[{raw_comp} | {resolved_sect} | chunk_{cidx}]"

    cleaned = _RAW_PIPE_TAG_RE.sub(_replace_match, answer)
    # Clean up whitespace artifacts left after stripping invalid inline citations
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"[ \t]+([.,;:!?])", r"\1", cleaned)
    cleaned = cleaned.strip()

    if total_citations > 0:
        grounding_rate = round(grounded_occurrences / total_citations, 4)
    else:
        grounding_rate = 1.0 if _ABSTENTION_RE.search(cleaned) else 0.0

    return {
        "cleaned_answer":          cleaned,
        "verified_citations":      verified_citations,
        "rejected_citations":      rejected_citations,
        "total_citations":         total_citations,
        "citation_grounding_rate": grounding_rate,
    }


# ── LLM dispatch ─────────────────────────────────────────────────────────────

def _call_gemini_fallback(prompt: str, max_tokens: int = 400) -> Optional[str]:
    if not GEMINI_API_KEY:
        return None
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{GEMINI_JUDGE_MODEL}:generateContent?key={GEMINI_API_KEY}"
    )
    payload = json.dumps({
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.0, "maxOutputTokens": max(max_tokens * 2, 512)},
    }).encode("utf-8")
    for attempt in range(3):
        try:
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
                text = "".join(p.get("text", "") for p in parts).strip()
                if text:
                    return text
        except Exception:
            time.sleep(1.5 * (attempt + 1))
    return None


_GROQ_COOLDOWN_UNTIL = 0.0


def _llm_generate(
    prompt: str,
    use_groq: bool,
    model: str = None,
    max_tokens: int = 400,
) -> str:
    global _GROQ_COOLDOWN_UNTIL
    if use_groq:
        if time.time() < _GROQ_COOLDOWN_UNTIL and GEMINI_API_KEY:
            gem_text = _call_gemini_fallback(prompt, max_tokens=max_tokens)
            if gem_text:
                return gem_text
        from groq import Groq
        m = model or GROQ_MODEL
        client = Groq(api_key=GROQ_API_KEY)
        last_err = None
        for attempt in range(2):
            try:
                response = client.chat.completions.create(
                    model=m,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.0,
                    max_tokens=max_tokens,
                )
                content = (response.choices[0].message.content or "").strip()
                content = re.sub(r"<think>[\s\S]*?</think>", "", content).strip()
                if content:
                    return content
                raise RuntimeError("Empty completion content")
            except Exception as e:
                last_err = e
                if "429" in str(e) or "rate" in str(e).lower():
                    _GROQ_COOLDOWN_UNTIL = time.time() + 45.0
                    gem_text = _call_gemini_fallback(prompt, max_tokens=max_tokens)
                    if gem_text:
                        return gem_text
                    time.sleep(2.0 * (attempt + 1))
                    continue
                break
        gem_text = _call_gemini_fallback(prompt, max_tokens=max_tokens)
        if gem_text:
            return gem_text
        return f"Groq error: {last_err}"
    else:
        try:
            response = ollama.generate(
                model=LLM_MODEL,
                prompt=prompt,
                options={"temperature": 0.0, "num_predict": max_tokens},
            )
            return response["response"].strip()
        except Exception as e:
            return f"Ollama error: {e}"


# ── RAG pipeline ──────────────────────────────────────────────────────────────

class RAGRetrieval:
    def __init__(self, use_groq: bool = False):
        self.use_groq = use_groq
        self.embedder = EmbeddingGenerator()
        self.qdrant = QdrantManager()
        self.decomposer = QueryDecomposer(use_groq=use_groq)
        self.reranker = get_reranker()
        self._bm25_corpus = self._load_bm25_corpus()
        self._verify_llm()

    def _load_bm25_corpus(self) -> List[str]:
        import gzip
        import os
        try:
            with open(BM25_CORPUS_PATH, "rb") as f:
                corpus = pickle.load(f)
            self.qdrant.init_bm25(corpus)
            print(f"✅ BM25 corpus loaded — {len(corpus)} chunks")
            return corpus
        except FileNotFoundError:
            gz_path = BM25_CORPUS_PATH + ".gz"
            if os.path.exists(gz_path):
                with gzip.open(gz_path, "rb") as f:
                    corpus = pickle.load(f)
                self.qdrant.init_bm25(corpus)
                print(f"✅ BM25 corpus loaded (gz) — {len(corpus)} chunks")
                return corpus
            print("⚠️  bm25_corpus.pkl not found — run set_up.py first")
            return []

    def _verify_llm(self):
        if self.use_groq:
            if not GROQ_API_KEY:
                raise ValueError("GROQ_API_KEY not set in .env")
            print(f"✅ LLM backend: Groq ({GROQ_MODEL})")
        else:
            try:
                ollama.generate(model=LLM_MODEL, prompt="test", options={"num_predict": 1})
                print(f"✅ LLM backend: Ollama ({LLM_MODEL})")
            except Exception as e:
                print(f"❌ Ollama not reachable — run: ollama pull {LLM_MODEL}")
                raise e

    # ── Legacy dense-only path (RAGAS / DeepEval baseline) ────────────────────

    def query(
        self,
        question: str,
        filters: Optional[Dict[str, Any]] = None,
        top_k: int = RETRIEVAL_TOP_K,
    ) -> Dict[str, Any]:
        query_embedding = self.embedder.generate_embedding(question)
        results = self.qdrant.search(
            query_vector=query_embedding,
            filters=filters,
            limit=top_k,
        )
        if not results:
            return {
                "answer":                  "No relevant information found.",
                "citations":               [],
                "verified_citations":      [],
                "rejected_citations":      [],
                "citation_grounding_rate": 1.0,
                "sources":                 [],
                "chunks_used":             [],
            }
        raw_answer = self._generate_answer(question, results)
        grounding = validate_and_ground_citations(raw_answer, results)
        return {
            "answer":                  grounding["cleaned_answer"],
            "citations":               grounding["verified_citations"],
            "verified_citations":      grounding["verified_citations"],
            "rejected_citations":      grounding["rejected_citations"],
            "citation_grounding_rate": grounding["citation_grounding_rate"],
            "sources":                 results,
            "chunks_used":             results,
        }

    # ── Main upgraded pipeline ────────────────────────────────────────────────

    def query_with_decomposition(
        self,
        question: str,
        top_k: int = RETRIEVAL_TOP_K,
    ) -> Dict[str, Any]:
        t_start = time.time()

        decomposition = self.decomposer.decompose_query(question)
        sub_queries = decomposition["sub_queries"]

        def run_branch(sq: Dict[str, Any]) -> Dict[str, Any]:
            t0 = time.time()
            filters = self.decomposer.route_to_company(sq)
            query_text = sq["sub_query"]

            query_embedding = self.embedder.generate_embedding(query_text)
            sparse_vector = self.qdrant.build_bm25_sparse_vector(
                query_text,
                self._bm25_corpus,
            )

            t1 = time.time()
            chunks = self.qdrant.hybrid_search(
                query_text=query_text,
                query_embedding=query_embedding,
                sparse_vector=sparse_vector,
                filters=filters,
                top_k=top_k,
            )
            t2 = time.time()
            reranked = self.reranker.rerank(query_text, chunks, top_k=RERANKER_TOP_K)
            t3 = time.time()
            raw_branch_answer = self._generate_answer(query_text, reranked)
            branch_grounding = validate_and_ground_citations(raw_branch_answer, reranked)
            t4 = time.time()

            print(
                f"  [{sq.get('company', 'general')}] "
                f"embed={t1-t0:.2f}s  search={t2-t1:.2f}s  "
                f"rerank={t3-t2:.2f}s  gen={t4-t3:.2f}s"
            )

            return {
                "sub_query":               query_text,
                "company":                 sq.get("company"),
                "answer":                  branch_grounding["cleaned_answer"],
                "sources":                 reranked,
                "verified_citations":      branch_grounding["verified_citations"],
                "citation_grounding_rate": branch_grounding["citation_grounding_rate"],
                "latency": {
                    "embed":  round(t1 - t0, 2),
                    "search": round(t2 - t1, 2),
                    "rerank": round(t3 - t2, 2),
                    "gen":    round(t4 - t3, 2),
                },
            }

        sub_results = [None] * len(sub_queries)
        with ThreadPoolExecutor(max_workers=min(len(sub_queries), 4)) as ex:
            futures = {ex.submit(run_branch, sq): i for i, sq in enumerate(sub_queries)}
            for future in as_completed(futures):
                sub_results[futures[future]] = future.result()

        # Interleave chunks round-robin across branches so top-K slices always include all compared companies
        seen, all_chunks = set(), []
        max_branch_len = max((len(r.get("sources", [])) for r in sub_results), default=0)
        for depth in range(max_branch_len):
            for r in sub_results:
                srcs = r.get("sources", [])
                if depth < len(srcs):
                    c = srcs[depth]
                    key = f"{c.get('company')}_{c.get('section')}_{c.get('chunk_index')}"
                    if key not in seen:
                        seen.add(key)
                        all_chunks.append(c)

        if decomposition["needs_decomposition"] and len(sub_results) > 1:
            raw_final = self.decomposer.synthesize_answers(question, sub_results)
        else:
            raw_final = sub_results[0]["answer"]

        grounding = validate_and_ground_citations(raw_final, all_chunks)

        total_latency = round(time.time() - t_start, 2)
        print(f"  total={total_latency}s")

        return {
            "answer":                  grounding["cleaned_answer"],
            "citations":               grounding["verified_citations"],
            "verified_citations":      grounding["verified_citations"],
            "rejected_citations":      grounding["rejected_citations"],
            "citation_grounding_rate": grounding["citation_grounding_rate"],
            "chunks_used":             all_chunks,
            "decomposition":           decomposition,
            "sub_results":             sub_results,
            "total_latency":           total_latency,
        }

    # ── Answer generation ─────────────────────────────────────────────────────

    def _generate_answer(self, question: str, chunks: List[Dict[str, Any]]) -> str:
        # Preserve chunks unless rerank_score explicitly gates them out
        has_rerank = any("rerank_score" in c for c in chunks)
        if has_rerank:
            confident = [c for c in chunks if c.get("rerank_score", 0) > 1.0]
            if not confident:
                confident = chunks[:2]
        else:
            confident = chunks

        selected = confident[:RERANKER_TOP_K]
        context = "\n\n".join([
            (
                f"SOURCE TAG: [{str(c.get('company', 'unknown')).lower()} | "
                f"{str(c.get('section', 'general')).lower()} | "
                f"chunk_{c.get('chunk_index', 0)}]\n"
                f"{c['text']}"
            )
            for c in selected
        ])

        prompt = f"""You are a senior financial analyst reviewing SEC 10-K filings.
Answer the question directly and accurately using ONLY the context below.

STRICT RULES:
- Copy the exact SOURCE TAG from the context header after every factual claim, e.g. [microsoft | mda | chunk_42] or [apple | financials | chunk_194].
- NEVER write literal placeholder words like [company | section | chunk_index] or [company | section | chunk_216] — always use the real company name, section name, and chunk number from the SOURCE TAG.
- When reporting earnings per share (EPS), state Diluted EPS (and Basic EPS if also shown in context).
- If a specific figure is NOT explicitly stated in the context, write "not stated in filing."
- Never estimate, infer, or use external knowledge outside the context.
- If the context does not contain information relevant to the question, write "Insufficient context to answer."
- Be concise and direct (maximum 150 words).

Context:
{context}

Question: {question}

Answer:"""
        return _llm_generate(prompt, self.use_groq, max_tokens=360)

    # ── Citation parser (backward-compatible method) ──────────────────────────

    def _parse_citations(self, answer: str) -> List[Dict[str, Any]]:
        return parse_citations(answer)
