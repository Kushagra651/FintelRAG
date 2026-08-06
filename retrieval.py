# retrieval.py — core RAG orchestration layer.
#
# Pipeline: regex detection → parallel hybrid search → LLM reranking → generation
# Two-model strategy: 8b (fast) for scoring + generation, 70b (smart) for synthesis.

import pickle
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional

import ollama

from config import (
    BM25_CORPUS_PATH, GROQ_API_KEY, GROQ_MODEL,
    LLM_MODEL, RERANKER_TOP_K, RETRIEVAL_TOP_K
)
from embeddings import EmbeddingGenerator
from qdrant_manager import QdrantManager
from query_decomposition import QueryDecomposer
from reranker import get_reranker


# ── LLM dispatch ─────────────────────────────────────────────────────────────

def _llm_generate(prompt: str, use_groq: bool, model: str = None, max_tokens: int = 400) -> str:
    # Single dispatch so every call site is one line — model param allows
    # per-call override (e.g. 70b for synthesis, 8b for generation).
    if use_groq:
        try:
            from groq import Groq
            m = model or GROQ_MODEL
            client = Groq(api_key=GROQ_API_KEY)
            response = client.chat.completions.create(
                model=m,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=max_tokens
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            return f"Groq error: {e}"
    else:
        try:
            response = ollama.generate(
                model=LLM_MODEL,
                prompt=prompt,
                options={"temperature": 0.1, "num_predict": max_tokens}
            )
            return response['response'].strip()
        except Exception as e:
            return f"Ollama error: {e}"


# ── RAG pipeline ──────────────────────────────────────────────────────────────

class RAGRetrieval:
    def __init__(self, use_groq: bool = False):
        self.use_groq   = use_groq
        self.embedder   = EmbeddingGenerator()
        self.qdrant     = QdrantManager()
        self.decomposer = QueryDecomposer(use_groq=use_groq)
        self.reranker   = get_reranker()
        # BM25 corpus loaded from pickle — sub-second vs 200s+ Qdrant scroll.
        self._bm25_corpus = self._load_bm25_corpus()
        self._verify_llm()

    def _load_bm25_corpus(self) -> List[str]:
        # Pickle written by set_up.py at index time; reading here is O(1)
        # relative to scrolling all Qdrant points on every cold start.
        try:
            with open(BM25_CORPUS_PATH, "rb") as f:
                corpus = pickle.load(f)
            self.qdrant.init_bm25(corpus)
            print(f"✅ BM25 corpus loaded — {len(corpus)} chunks")
            return corpus
        except FileNotFoundError:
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

    # ── Legacy dense-only path (RAGAS baseline) ───────────────────────────────

    def query(
        self,
        question: str,
        filters: Optional[Dict[str, Any]] = None,
        top_k: int = RETRIEVAL_TOP_K
    ) -> Dict[str, Any]:
        # Dense-only path preserved for before/after eval — do not add hybrid
        # search here or baseline numbers become invalid.
        query_embedding = self.embedder.generate_embedding(question)
        results = self.qdrant.search(
            query_vector=query_embedding, filters=filters, limit=top_k
        )
        if not results:
            return {"answer": "No relevant information found.", "sources": [], "chunks_used": []}
        answer = self._generate_answer(question, results)
        return {"answer": answer, "sources": results, "chunks_used": results}

    # ── Main pipeline ─────────────────────────────────────────────────────────

    def query_with_decomposition(
        self,
        question: str,
        top_k: int = RETRIEVAL_TOP_K
    ) -> Dict[str, Any]:
        t_start = time.time()

        decomposition = self.decomposer.decompose_query(question)
        sub_queries   = decomposition["sub_queries"]

        def run_branch(sq: Dict[str, Any]) -> Dict[str, Any]:
            t0          = time.time()
            filters     = self.decomposer.route_to_company(sq)
            query_text  = sq["sub_query"]

            query_embedding = self.embedder.generate_embedding(query_text)
            sparse_vector   = self.qdrant.build_bm25_sparse_vector(
                query_text, self._bm25_corpus
            )

            t1     = time.time()
            chunks = self.qdrant.hybrid_search(
                query_text=query_text,
                query_embedding=query_embedding,
                sparse_vector=sparse_vector,
                filters=filters,
                top_k=top_k
            )
            t2       = time.time()
            reranked = self.reranker.rerank(query_text, chunks, top_k=RERANKER_TOP_K)
            t3       = time.time()
            answer   = self._generate_answer(query_text, reranked)
            t4       = time.time()

            print(
                f"  [{sq.get('company','general')}] "
                f"embed={t1-t0:.2f}s  search={t2-t1:.2f}s  "
                f"rerank={t3-t2:.2f}s  gen={t4-t3:.2f}s"
            )

            return {
                "sub_query": query_text,
                "company":   sq.get("company"),
                "answer":    answer,
                "sources":   reranked,
                "latency": {
                    "embed":  round(t1 - t0, 2),
                    "search": round(t2 - t1, 2),
                    "rerank": round(t3 - t2, 2),
                    "gen":    round(t4 - t3, 2),
                }
            }

        # Parallel branch execution — comparative queries run branches
        # concurrently so latency = max(branch) not sum(branches).
        sub_results = [None] * len(sub_queries)
        with ThreadPoolExecutor(max_workers=min(len(sub_queries), 4)) as ex:
            futures = {ex.submit(run_branch, sq): i for i, sq in enumerate(sub_queries)}
            for future in as_completed(futures):
                sub_results[futures[future]] = future.result()

        # Use 70b model for synthesis — the one place where reasoning quality
        # over speed matters: combining two company-scoped answers into a
        # coherent comparison requires stronger instruction-following.
        if decomposition["needs_decomposition"] and len(sub_results) > 1:
            final_answer = self.decomposer.synthesize_answers(question, sub_results)
        else:
            final_answer = sub_results[0]["answer"]

        citations = self._parse_citations(final_answer)

        seen, all_chunks = set(), []
        for r in sub_results:
            for c in r.get("sources", []):
                key = f"{c.get('company')}_{c.get('chunk_index')}"
                if key not in seen:
                    seen.add(key)
                    all_chunks.append(c)

        total_latency = round(time.time() - t_start, 2)
        print(f"  total={total_latency}s")

        return {
            "answer":        final_answer,
            "citations":     citations,
            "chunks_used":   all_chunks,
            "decomposition": decomposition,
            "sub_results":   sub_results,
            "total_latency": total_latency,
        }

    # ── Answer generation ─────────────────────────────────────────────────────

    def _generate_answer(self, question: str, chunks: List[Dict[str, Any]]) -> str:
        # Confidence gate: drop chunks with very low rerank scores before
        # passing to LLM — boilerplate chunks cause hallucinated figures.
        confident = [c for c in chunks if c.get("rerank_score", 0) > 1.0]
        if not confident:
            confident = chunks[:2]  # always pass minimum 2 as safety net

        context = "\n\n".join([
            f"[{c.get('company','?')} | {c.get('section','?')} | chunk_{c.get('chunk_index',0)}]\n{c['text']}"
            for c in confident[:RERANKER_TOP_K]
        ])

        # Strict output contract — every rule maps to a specific failure mode:
        # "not stated" rule → prevents number hallucination
        # citation rule    → every claim traceable to a filing
        # 150-word limit   → forces precision over verbosity
        prompt = f"""You are a senior financial analyst reviewing SEC 10-K filings.
Answer ONLY using the context below. Follow every rule strictly.

RULES:
- If a figure is NOT explicitly in the context, write "not stated in filing."
- Every factual claim MUST end with [company | section | chunk_index].
- Never estimate, infer, or use external knowledge.
- If context is insufficient, write "Insufficient context to answer."
- Maximum 150 words.

Context:
{context}

Question: {question}

Answer:"""
        return _llm_generate(prompt, self.use_groq, max_tokens=300)

    # ── Citation parser ───────────────────────────────────────────────────────

    def _parse_citations(self, answer: str) -> List[Dict[str, Any]]:
        # Regex matches [company | section | chunk_N] injected by the prompt —
        # parsed here so UI renders structured badges without re-processing.
        pattern = r'\[([a-z]+)\s*\|\s*([a-z_]+)\s*\|\s*chunk_(\d+)\]'
        return [
            {
                "company":     m.group(1),
                "section":     m.group(2),
                "chunk_index": int(m.group(3))
            }
            for m in re.finditer(pattern, answer, re.IGNORECASE)
        ]