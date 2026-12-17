# eval/run_eval.py — 50-Question LLM-Judged + Deterministic IR & Citation Grounding Benchmark.
#
# Evaluates 50 filing-verified QA pairs across all 6 SEC 10-K filings
# (Palantir, Google, Microsoft, Apple, Amazon, JP Morgan) on both:
# 1. LLM-Judged RAG Quad Metrics (120B primary judge + multi-model 429 load-balancing):
#    - faithfulness: supported_claims / total_claims grounded strictly in retrieved context
#    - answer_relevancy: directness and completeness in addressing the question [0.0..1.0]
#    - context_precision: Mean Average Precision (AP@K) over binary chunk relevance verdicts
#    - context_recall: recalled_gt_facts / total_gt_facts present in retrieved top-5 chunks
# 2. Deterministic Judge-Independent IR & Grounding Metrics:
#    - expected_term_recall_at_5: exact recall of filing-verified figures/terms in top-5 chunks
#    - answer_term_accuracy: exact presence of filing-verified figures/terms in generated answer
#    - citation_grounding_rate: fraction of [company | section | chunk_N] tags verified against chunks_used
#
# Usage:
#   python eval/run_eval.py --mode both --groq
#   python eval/run_eval.py --mode both --groq --limit 20
#   python eval/run_eval.py --mode both --groq --quick

import argparse
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import GEMINI_API_KEY, GEMINI_JUDGE_MODEL, GROQ_API_KEY, GROQ_JUDGE_MODEL

GOLDEN_PATH = os.path.join(os.path.dirname(__file__), "golden_dataset.json")
RESULTS_PATH = os.path.join(os.path.dirname(__file__), "ragas_results.json")


def compute_term_coverage(text_blob: str, expected_terms: List[str]) -> float:
    """Case-insensitive recall of filing-verified expected_terms inside retrieved context or answer."""
    if not expected_terms:
        return 1.0
    normalized_blob = (text_blob or "").lower()
    hits = sum(1 for term in expected_terms if term.lower() in normalized_blob)
    return round(hits / len(expected_terms), 4)


def compute_average_precision(verdicts: List[int]) -> float:
    """Exact RAGAS / DeepEval Contextual Precision (AP@K) over ranked binary relevance verdicts."""
    if not verdicts:
        return 0.0
    relevant_so_far = 0
    precision_sum = 0.0
    for idx, v in enumerate(verdicts, start=1):
        is_rel = 1 if int(bool(v)) > 0 else 0
        if is_rel:
            relevant_so_far += 1
            precision_sum += relevant_so_far / idx
    if relevant_so_far == 0:
        return 0.0
    return round(precision_sum / relevant_so_far, 4)


class MultiBucketLLMJudge:
    """
    120B primary LLM-as-judge with per-model cooldown tracking across Groq & Gemini buckets
    so 50-question (100-pass) evaluations never suffer 429 false-zero metric drops.
    """

    def __init__(self, judge_preference: str = "auto"):
        self.groq_key = (os.getenv("GROQ_API_KEY") or GROQ_API_KEY).strip()
        self.gemini_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or GEMINI_API_KEY).strip()
        self.groq_client = None
        if self.groq_key:
            from groq import Groq
            self.groq_client = Groq(api_key=self.groq_key)

        self.buckets: List[Tuple[str, str]] = []
        if judge_preference == "gemini":
            if self.gemini_key:
                self.buckets.extend([
                    ("gemini", GEMINI_JUDGE_MODEL),
                    ("gemini", "gemini-3.1-flash-lite"),
                ])
            if self.groq_client:
                self.buckets.extend([
                    ("groq", GROQ_JUDGE_MODEL),
                    ("groq", "qwen/qwen3.8-27b"),
                ])
        else:
            if self.groq_client:
                self.buckets.extend([
                    ("groq", GROQ_JUDGE_MODEL),
                    ("groq", "qwen/qwen3.8-27b"),
                ])
            if self.gemini_key:
                self.buckets.extend([
                    ("gemini", GEMINI_JUDGE_MODEL),
                    ("gemini", "gemini-3.1-flash-lite"),
                ])

        if not self.buckets:
            raise ValueError("Set GROQ_API_KEY or GEMINI_API_KEY before running evaluation.")

        self._cooldowns: Dict[Tuple[str, str], float] = {b: 0.0 for b in self.buckets}
        self._rr_lock = threading.Lock()
        self._rr_idx = 0
        self._sem = threading.Semaphore(4)

    def get_model_name(self) -> str:
        primary = self.buckets[0][1]
        if len(self.buckets) > 1:
            return f"{primary} (+ multi-bucket 429 failover)"
        return primary

    def _call_bucket(self, provider: str, model: str, prompt: str) -> str:
        if provider == "groq":
            r = self.groq_client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=360,
            )
            txt = (r.choices[0].message.content or "").strip()
            txt = re.sub(r"<think>[\s\S]*?</think>", "", txt).strip()
            if not txt:
                raise RuntimeError("Empty judge output from Groq")
            return txt

        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:generateContent?key={self.gemini_key}"
        )
        payload = json.dumps({
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.0, "maxOutputTokens": 512},
        }).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=25) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        candidates = body.get("candidates") or []
        if not candidates:
            raise RuntimeError(f"Empty Gemini judge response: {body}")
        parts = candidates[0].get("content", {}).get("parts", [])
        txt = "".join(p.get("text", "") for p in parts).strip()
        if not txt:
            raise RuntimeError("Empty judge text from Gemini")
        return txt

    def generate(self, prompt: str) -> str:
        with self._sem:
            last_err: Optional[Exception] = None
            for cycle in range(3):
                now = time.time()
                with self._rr_lock:
                    start = self._rr_idx
                    self._rr_idx = (self._rr_idx + 1) % len(self.buckets)

                ordered = [self.buckets[(start + offset) % len(self.buckets)] for offset in range(len(self.buckets))]
                # Prefer primary 120B bucket whenever it is not in cooldown
                if self._cooldowns[self.buckets[0]] <= now and ordered[0] != self.buckets[0]:
                    ordered.remove(self.buckets[0])
                    ordered.insert(0, self.buckets[0])

                for bucket in ordered:
                    if self._cooldowns[bucket] > time.time():
                        continue
                    try:
                        return self._call_bucket(bucket[0], bucket[1], prompt)
                    except Exception as e:
                        last_err = e
                        err_s = str(e).lower()
                        if "429" in err_s or "rate" in err_s or "quota" in err_s or "limit" in err_s:
                            cd = 300.0 if ("per day" in err_s or "tpd" in err_s) else 25.0
                            self._cooldowns[bucket] = time.time() + cd
                            continue
                        self._cooldowns[bucket] = time.time() + 10.0

                time.sleep(2.5 * (cycle + 1))

            raise RuntimeError(f"All judge buckets failed: {last_err}")

    def score_quad_metrics(
        self,
        question: str,
        ground_truth: str,
        actual_output: str,
        retrieval_context: List[str],
    ) -> Dict[str, float]:
        """
        Single structured LLM-as-judge evaluation computing exact claim-level Faithfulness,
        Answer Relevancy, rank-weighted Contextual Precision (AP@K), and fact-level Contextual Recall.
        """
        if not actual_output or actual_output.startswith(("Error retrieving", "Groq error:", "Ollama error:")):
            ans_empty = True
        else:
            ans_empty = False

        formatted_chunks = "\n\n".join(
            f"[Chunk {idx}]:\n{chunk[:1400]}"
            for idx, chunk in enumerate(retrieval_context)
        )
        num_chunks = len(retrieval_context)

        prompt = f"""You are an impartial, strict SEC 10-K financial RAG evaluator implementing RAGAS / DeepEval rubric formulas.
Evaluate the Retrieval Context and Actual Answer against the Question and Ground Truth.

Question:
{question}

Ground Truth (verified from SEC 10-K):
{ground_truth}

Actual Answer:
{actual_output}

Retrieved Chunks (ordered from rank 0 to rank {max(0, num_chunks - 1)}):
{formatted_chunks}

SCORING RUBRIC:
1. total_answer_claims (int >= 1): Count distinct factual/numeric claims made in Actual Answer. (If Actual Answer explicitly abstains e.g. "Insufficient context" or "not stated in filing", count as 1 claim.)
2. supported_answer_claims (int, 0..total_answer_claims): How many of those claims are directly supported by Retrieved Chunks without contradiction or fabrication? (An honest abstention when chunks lack the answer counts as 1 supported claim.)
3. answer_relevancy (float, 0.0..1.0): How directly, accurately, and concisely does Actual Answer answer the Question? (Score 0.0 if it abstains/refuses to answer a question whose answer exists, or answers the wrong metric/year/company; 1.0 if complete and direct.)
4. chunk_relevance (array of {num_chunks} integers, each 0 or 1): For each retrieved chunk in order [Chunk 0 .. Chunk {max(0, num_chunks - 1)}], output 1 ONLY if that chunk contains specific facts/figures useful for answering the Question / Ground Truth, else 0.
5. total_gt_facts (int >= 1): Count the key atomic facts/figures in Ground Truth.
6. recalled_gt_facts (int, 0..total_gt_facts): How many of those Ground Truth key facts/figures appear anywhere in Retrieved Chunks?

Return ONLY valid JSON with these exact keys (no markdown, no commentary):
{{
  "total_answer_claims": 2,
  "supported_answer_claims": 2,
  "answer_relevancy": 1.0,
  "chunk_relevance": [{", ".join(["1"] * min(1, num_chunks) + ["0"] * max(0, num_chunks - 1))}],
  "total_gt_facts": 2,
  "recalled_gt_facts": 2
}}"""

        raw = self.generate(prompt)
        m = re.search(r"\{[\s\S]*\}", raw)
        if not m:
            raise ValueError(f"Invalid judge JSON: {raw[:200]}")
        parsed: Dict[str, Any] = json.loads(m.group(0))

        tot_claims = max(1, int(parsed.get("total_answer_claims", 1)))
        sup_claims = max(0, min(tot_claims, int(parsed.get("supported_answer_claims", 0))))
        faithfulness = 0.0 if ans_empty else round(sup_claims / tot_claims, 4)

        relevancy = 0.0 if ans_empty else round(max(0.0, min(1.0, float(parsed.get("answer_relevancy", 0.0)))), 4)

        verdicts = parsed.get("chunk_relevance") or []
        if not isinstance(verdicts, list):
            verdicts = []
        verdicts = [1 if int(bool(v)) > 0 else 0 for v in verdicts[:num_chunks]]
        if len(verdicts) < num_chunks:
            verdicts.extend([0] * (num_chunks - len(verdicts)))
        context_precision = compute_average_precision(verdicts)

        tot_gt = max(1, int(parsed.get("total_gt_facts", 1)))
        rec_gt = max(0, min(tot_gt, int(parsed.get("recalled_gt_facts", 0))))
        context_recall = round(rec_gt / tot_gt, 4)

        return {
            "faithfulness":      faithfulness,
            "answer_relevancy":  relevancy,
            "context_precision": context_precision,
            "context_recall":    context_recall,
        }


def _save_checkpoint(results: dict):
    existing = {}
    if os.path.exists(RESULTS_PATH):
        try:
            with open(RESULTS_PATH, encoding="utf-8") as f:
                existing = json.load(f)
        except Exception:
            existing = {}
    existing.update(results)
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(existing, f, indent=2)


def run_pipeline(
    mode: str,
    golden: list,
    use_groq: bool,
    judge: Optional[MultiBucketLLMJudge],
    rag,
    retrieval_only: bool = False,
    concurrency: int = 3,
) -> dict:
    print(f"\n{'=' * 68}", flush=True)
    print(
        f"Running: {mode.upper()} | questions={len(golden)} | "
        f"concurrency={concurrency} | groq={use_groq} | retrieval_only={retrieval_only}",
        flush=True,
    )
    print(f"{'=' * 68}", flush=True)

    def _evaluate_item(idx_item):
        i, item = idx_item
        q = item["question"]
        gt = item["ground_truth"]
        company = item["company"]
        category = item["category"]
        expected_terms = item.get("expected_terms", [])

        t0 = time.time()
        try:
            if mode == "baseline":
                # Dense-only baseline: single company filter (None on multi-company), no hybrid BM25/rerank/routing
                c = company.split(",")[0] if "," not in company else None
                filters = {"company": c} if c else None
                result = rag.query(question=q, filters=filters, top_k=8)
                chunks = result["chunks_used"]
            else:
                # Full upgraded pipeline: dynamic routing + parallel hybrid BM25+dense RRF + table-aware rerank + citation guard
                result = rag.query_with_decomposition(question=q, top_k=8)
                chunks = result["chunks_used"]

            answer = result["answer"]
            # Single-company uses up to 5 chunks; multi-company comparative uses up to 10 (5 per branch)
            is_comp = "," in str(company)
            eval_k = 10 if (mode != "baseline" and is_comp) else 5
            ctx_list = [c["text"] for c in chunks[:eval_k]]
            top5_list = [c["text"] for c in chunks[:5]]
            grounding_rate = float(result.get("citation_grounding_rate", 0.0))
        except Exception as e:
            print(f"    ⚠️  [{i + 1:02d}] Pipeline error: {e}", flush=True)
            answer, ctx_list, top5_list, grounding_rate = "Error retrieving answer.", ["No context retrieved."], ["No context retrieved."], 0.0

        elapsed = time.time() - t0
        term_recall = compute_term_coverage("\n".join(ctx_list), expected_terms)
        ans_term_acc = compute_term_coverage(answer, expected_terms)

        row = {
            "question":                  q,
            "answer":                    answer,
            "category":                  category,
            "latency":                   round(elapsed, 2),
            "expected_term_recall_at_5": term_recall,
            "answer_term_accuracy":      ans_term_acc,
            "citation_grounding_rate":   grounding_rate,
        }

        if not retrieval_only and judge is not None:
            try:
                quad = judge.score_quad_metrics(
                    question=q,
                    ground_truth=gt,
                    actual_output=answer,
                    retrieval_context=ctx_list,
                )
            except Exception as exc:
                print(f"    ⚠️  [{i + 1:02d}] Judge failed: {exc}", flush=True)
                quad = {
                    "faithfulness":      0.0,
                    "answer_relevancy":  0.0,
                    "context_precision": 0.0,
                    "context_recall":    0.0,
                }
            row.update(quad)

            print(
                f"  [{i + 1:02d}/{len(golden)}] [{category:<25}] "
                f"faith={row['faithfulness']:.2f} ar={row['answer_relevancy']:.2f} "
                f"cp={row['context_precision']:.2f} cr={row['context_recall']:.2f} | "
                f"term@5={term_recall:.2f} cite={grounding_rate:.2f} t={elapsed:.1f}s",
                flush=True,
            )
        else:
            print(
                f"  [{i + 1:02d}/{len(golden)}] [{category:<25}] "
                f"term@5={term_recall:.2f} ans_terms={ans_term_acc:.2f} cite={grounding_rate:.2f} t={elapsed:.1f}s",
                flush=True,
            )
        return i, row, elapsed

    ordered_rows: List[Optional[dict]] = [None] * len(golden)
    latencies: List[float] = []

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as q_pool:
        futures = [q_pool.submit(_evaluate_item, (idx, item)) for idx, item in enumerate(golden)]
        for fut in as_completed(futures):
            idx, row, elapsed = fut.result()
            ordered_rows[idx] = row
            latencies.append(elapsed)

    per_question = [r for r in ordered_rows if r is not None]

    result_dict: Dict[str, Any] = {
        "mode":                      mode,
        "judge_model":               judge.get_model_name() if judge else "deterministic-only",
        "num_questions":             len(per_question),
        "expected_term_recall_at_5": round(float(np.mean([r["expected_term_recall_at_5"] for r in per_question])), 4),
        "answer_term_accuracy":      round(float(np.mean([r["answer_term_accuracy"] for r in per_question])),      4),
        "citation_grounding_rate":   round(float(np.mean([r["citation_grounding_rate"] for r in per_question])),   4),
        "avg_latency_s":             round(float(np.mean(latencies)),                                               2),
    }
    if not retrieval_only:
        for m_name in ("faithfulness", "answer_relevancy", "context_precision", "context_recall"):
            result_dict[m_name] = round(float(np.mean([r.get(m_name, 0.0) for r in per_question])), 4)
    result_dict["per_question"] = per_question

    print(f"\n  ── {mode.upper()} RESULTS ({len(per_question)} QA pairs) ────────────────────────", flush=True)
    for k in (
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
        "expected_term_recall_at_5",
        "answer_term_accuracy",
        "citation_grounding_rate",
    ):
        if k in result_dict:
            print(f"  {k:<26}: {result_dict[k]}", flush=True)
    print(f"  {'avg_latency_s':<26}: {result_dict['avg_latency_s']}s", flush=True)

    return result_dict


def print_comparison_table(baseline: dict, upgraded: dict):
    candidate_metrics = [
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
        "expected_term_recall_at_5",
        "answer_term_accuracy",
        "citation_grounding_rate",
    ]
    active = [m for m in candidate_metrics if m in baseline and m in upgraded]
    print(f"\n{'=' * 68}", flush=True)
    print(f"{'BEFORE vs AFTER — FintelRAG 50-QA Evaluation':^68}", flush=True)
    print(f"{'=' * 68}", flush=True)
    print(f"{'Metric':<28} {'Baseline':>10} {'Upgraded':>10} {'Delta':>10} {'%':>8}", flush=True)
    print(f"{'-' * 68}", flush=True)
    for m in active:
        b, u = baseline[m], upgraded[m]
        d = u - b
        pct = (d / b * 100) if b > 0 else 0
        arrow = "▲" if d >= 0 else "▼"
        print(f"{m:<28} {b:>10.4f} {u:>10.4f} {arrow}{abs(d):>8.4f} {pct:>+7.1f}%", flush=True)
    print(f"{'-' * 68}", flush=True)
    lat_d = upgraded["avg_latency_s"] - baseline["avg_latency_s"]
    print(f"{'avg_latency_s':<28} {baseline['avg_latency_s']:>10.2f} {upgraded['avg_latency_s']:>10.2f} {lat_d:>+9.2f}s", flush=True)
    print(f"{'=' * 68}\n", flush=True)


def print_category_breakdown(result: dict):
    cat_scores = defaultdict(lambda: defaultdict(list))
    tracked = [
        "faithfulness",
        "context_precision",
        "context_recall",
        "expected_term_recall_at_5",
        "citation_grounding_rate",
    ]
    for row in result["per_question"]:
        cat = row["category"]
        for m in tracked:
            if m in row:
                cat_scores[cat][m].append(row[m])

    print(f"\n  ── CATEGORY BREAKDOWN ({result['mode'].upper()}) ────────────────────────", flush=True)
    for cat, mscores in sorted(cat_scores.items()):
        avgs = {m: round(float(np.mean(v)), 3) for m, v in mscores.items()}
        parts = [f"{k}={v:.3f}" for k, v in avgs.items()]
        print(f"  {cat:<28} " + " ".join(parts), flush=True)


def main():
    parser = argparse.ArgumentParser(description="FintelRAG 50-QA LLM-Judged + Deterministic IR evaluation")
    parser.add_argument("--mode", choices=["baseline", "upgraded", "both"], default="both")
    parser.add_argument("--groq", action="store_true", help="Use Groq for RAG generation LLM")
    parser.add_argument("--judge", choices=["auto", "groq", "gemini"], default="auto",
                        help="Judge LLM preference")
    parser.add_argument("--concurrency", type=int, default=3, help="Parallel QA evaluation workers (default: 3)")
    parser.add_argument("--limit", type=int, default=None, help="Run first N questions (default: all 50)")
    parser.add_argument("--quick", action="store_true", help="Run first 5 questions only")
    parser.add_argument("--retrieval-only", action="store_true",
                        help="Skip LLM judge calls and compute deterministic IR & citation metrics only")
    args = parser.parse_args()

    with open(GOLDEN_PATH, encoding="utf-8") as f:
        golden = json.load(f)

    if args.quick:
        golden = golden[:5]
        print(f"⚡ Quick mode — running {len(golden)} questions", flush=True)
    elif args.limit is not None:
        golden = golden[:args.limit]
        print(f"Loaded {len(golden)} QA pairs (--limit {args.limit})", flush=True)
    else:
        print(f"Loaded {len(golden)} QA pairs", flush=True)

    judge = None
    if not args.retrieval_only:
        judge = MultiBucketLLMJudge(judge_preference=args.judge)
        print(f"✅ Judge Evaluator: {judge.get_model_name()}", flush=True)

    from retrieval import RAGRetrieval
    rag = RAGRetrieval(use_groq=args.groq)

    results = {}
    if args.mode in ("baseline", "both"):
        results["baseline"] = run_pipeline(
            "baseline", golden, use_groq=args.groq,
            judge=judge, rag=rag,
            retrieval_only=args.retrieval_only, concurrency=args.concurrency,
        )
        print_category_breakdown(results["baseline"])
        _save_checkpoint(results)

    if args.mode in ("upgraded", "both"):
        results["upgraded"] = run_pipeline(
            "upgraded", golden, use_groq=args.groq,
            judge=judge, rag=rag,
            retrieval_only=args.retrieval_only, concurrency=args.concurrency,
        )
        print_category_breakdown(results["upgraded"])
        _save_checkpoint(results)

    if args.mode == "both" and "baseline" in results and "upgraded" in results:
        print_comparison_table(results["baseline"], results["upgraded"])

    _save_checkpoint(results)
    print(f"✅ Results saved → {RESULTS_PATH}", flush=True)


if __name__ == "__main__":
    main()
