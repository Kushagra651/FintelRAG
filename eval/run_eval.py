# eval/run_eval.py — DeepEval evaluation pipeline.
#
# Produces LLM-judged before/after metrics using Groq as the evaluation LLM.
# Replaces the broken embedding-cosine proxy metrics (context_precision=1.0 bug).
#
# Usage:
#   python eval/run_eval.py --mode both --groq
#   python eval/run_eval.py --mode baseline --groq
#   python eval/run_eval.py --mode upgraded --groq

import sys, os, json, argparse, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

GOLDEN_PATH  = os.path.join(os.path.dirname(__file__), "golden_dataset.json")
RESULTS_PATH = os.path.join(os.path.dirname(__file__), "ragas_results.json")


# ── DeepEval setup ────────────────────────────────────────────────────────────

def setup_deepeval():
    # Configure DeepEval to use Groq instead of OpenAI — avoids paid API.
    # GROQ_API_KEY must be set in .env before running.
    try:
        from deepeval.models import DeepEvalBaseLLM
        from groq import Groq
        import os

        class GroqEvaluator(DeepEvalBaseLLM):
            # Custom Groq evaluator — DeepEval natively supports OpenAI;
            # this adapter routes metric computation through Groq's free API.
            # Using 8b model — 10x fewer tokens than 70b, fits free TPD limit
            # across 20 questions × 4 metrics × 2 passes = 160 metric calls.
            def __init__(self):
                self.client = Groq(api_key=os.getenv("GROQ_API_KEY"))
                self.model  = "llama-3.1-8b-instant"

            def get_model_name(self):
                return self.model

            def load_model(self):
                return self

            def generate(self, prompt: str) -> str:
                r = self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.0,
                    max_tokens=1024
                )
                return r.choices[0].message.content.strip()

            async def a_generate(self, prompt: str) -> str:
                return self.generate(prompt)

        return GroqEvaluator()

    except ImportError:
        print("❌ DeepEval not installed. Run: pip install deepeval")
        sys.exit(1)


# ── Pipeline runner ───────────────────────────────────────────────────────────

def run_pipeline(mode: str, golden: list, use_groq: bool, evaluator, rag) -> dict:
    # rag passed in from main() — single shared instance avoids Qdrant file
    # lock error when baseline and upgraded both try to open qdrant_data/.
    from deepeval.metrics import (
        FaithfulnessMetric,
        AnswerRelevancyMetric,
        ContextualPrecisionMetric,
        ContextualRecallMetric,
    )
    from deepeval.test_case import LLMTestCase

    print(f"\n{'='*60}")
    print(f"Running: {mode.upper()} | groq={use_groq}")
    print(f"{'='*60}")

    # Initialise metrics once — each uses 70b Groq evaluator for LLM judgment.
    # threshold=0.5 is DeepEval default — not used for scoring, only pass/fail.
    metrics = {
        "faithfulness":      FaithfulnessMetric(threshold=0.5, model=evaluator, include_reason=False),
        "answer_relevancy":  AnswerRelevancyMetric(threshold=0.5, model=evaluator, include_reason=False),
        "context_precision": ContextualPrecisionMetric(threshold=0.5, model=evaluator, include_reason=False),
        "context_recall":    ContextualRecallMetric(threshold=0.5, model=evaluator, include_reason=False),
    }

    scores     = {k: [] for k in metrics}
    latencies  = []
    per_question = []

    for i, item in enumerate(golden):
        q        = item["question"]
        gt       = item["ground_truth"]
        company  = item["company"]
        category = item["category"]
        print(f"\n  [{i+1:02d}/{len(golden)}] [{category}] {q[:60]}...")

        t0 = time.time()
        try:
            if mode == "baseline":
                # Dense-only path — single company filter, no decomposition.
                c = company.split(",")[0] if "," not in company else None
                filters = {"company": c} if c else None
                result  = rag.query(question=q, filters=filters, top_k=8)
                chunks  = result["chunks_used"]
            else:
                # Full upgraded pipeline — hybrid + rerank + routing.
                result = rag.query_with_decomposition(question=q, top_k=8)
                chunks = result["chunks_used"]

            answer   = result["answer"]
            ctx_list = [c["text"] for c in chunks[:5]]

        except Exception as e:
            print(f"    ⚠️  Pipeline error: {e}")
            answer, ctx_list = "Error retrieving answer.", ["No context retrieved."]

        elapsed = time.time() - t0
        latencies.append(elapsed)

        # Build DeepEval test case
        test_case = LLMTestCase(
            input=q,
            actual_output=answer,
            expected_output=gt,
            retrieval_context=ctx_list
        )

        # Score each metric — sleep between calls to avoid TPD rate limit.
        # 8b model uses ~500-800 tokens per metric call vs 1500-2000 for 70b.
        row = {"question": q, "answer": answer, "category": category, "latency": round(elapsed, 2)}
        for metric_name, metric in metrics.items():
            try:
                time.sleep(1.5)  # 1.5s between metric calls — stays under TPM limit
                metric.measure(test_case)
                score = metric.score
            except Exception as e:
                print(f"    ⚠️  {metric_name} failed: {e}")
                score = 0.0
            scores[metric_name].append(score)
            row[metric_name] = round(score, 4)

        print(
            f"    faith={row.get('faithfulness',0):.3f} "
            f"ar={row.get('answer_relevancy',0):.3f} "
            f"cp={row.get('context_precision',0):.3f} "
            f"cr={row.get('context_recall',0):.3f} "
            f"t={elapsed:.1f}s"
        )
        per_question.append(row)

    import numpy as np
    result_dict = {
        "mode":              mode,
        "faithfulness":      round(float(np.mean(scores["faithfulness"])),      4),
        "answer_relevancy":  round(float(np.mean(scores["answer_relevancy"])),  4),
        "context_precision": round(float(np.mean(scores["context_precision"])), 4),
        "context_recall":    round(float(np.mean(scores["context_recall"])),    4),
        "avg_latency_s":     round(float(np.mean(latencies)),                   2),
        "per_question":      per_question,
    }

    print(f"\n  ── {mode.upper()} RESULTS ──────────────────────────────")
    print(f"  faithfulness      : {result_dict['faithfulness']}")
    print(f"  answer_relevancy  : {result_dict['answer_relevancy']}")
    print(f"  context_precision : {result_dict['context_precision']}")
    print(f"  context_recall    : {result_dict['context_recall']}")
    print(f"  avg_latency       : {result_dict['avg_latency_s']}s")

    return result_dict


# ── Comparison table ──────────────────────────────────────────────────────────

def print_comparison_table(baseline: dict, upgraded: dict):
    metrics = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
    print(f"\n{'='*60}")
    print(f"{'BEFORE vs AFTER — DeepEval Results':^60}")
    print(f"{'='*60}")
    print(f"{'Metric':<25} {'Baseline':>10} {'Upgraded':>10} {'Delta':>10} {'%':>8}")
    print(f"{'-'*60}")
    for m in metrics:
        b, u = baseline[m], upgraded[m]
        d    = u - b
        pct  = (d / b * 100) if b > 0 else 0
        arrow = "▲" if d >= 0 else "▼"
        print(f"{m:<25} {b:>10.4f} {u:>10.4f} {arrow}{abs(d):>8.4f} {pct:>+7.1f}%")
    print(f"{'-'*60}")
    lat_d = upgraded["avg_latency_s"] - baseline["avg_latency_s"]
    print(f"{'avg_latency_s':<25} {baseline['avg_latency_s']:>10.2f} {upgraded['avg_latency_s']:>10.2f} {lat_d:>+9.2f}s")
    print(f"{'='*60}\n")


# ── Category breakdown ────────────────────────────────────────────────────────

def print_category_breakdown(result: dict):
    from collections import defaultdict
    import numpy as np

    cat_scores = defaultdict(lambda: defaultdict(list))
    for row in result["per_question"]:
        cat = row["category"]
        for m in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]:
            if m in row:
                cat_scores[cat][m].append(row[m])

    print(f"\n  ── CATEGORY BREAKDOWN ({result['mode'].upper()}) ────────────────")
    for cat, mscores in sorted(cat_scores.items()):
        avgs = {m: round(float(np.mean(v)), 3) for m, v in mscores.items()}
        print(f"  {cat:<30} faith={avgs.get('faithfulness',0):.3f} "
              f"cp={avgs.get('context_precision',0):.3f} "
              f"cr={avgs.get('context_recall',0):.3f}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="FintelRAG DeepEval evaluation")
    parser.add_argument("--mode",  choices=["baseline", "upgraded", "both"], default="both",
                        help="Which pipeline to evaluate")
    parser.add_argument("--groq",  action="store_true",
                        help="Use Groq for pipeline LLM (recommended)")
    parser.add_argument("--quick", action="store_true",
                        help="Run first 5 questions only (smoke test)")
    args = parser.parse_args()

    with open(GOLDEN_PATH) as f:
        golden = json.load(f)

    if args.quick:
        golden = golden[:5]
        print(f"⚡ Quick mode — running {len(golden)} questions")
    else:
        print(f"Loaded {len(golden)} QA pairs")

    evaluator = setup_deepeval()
    print(f"✅ Evaluator: {evaluator.get_model_name()}")

    # Single RAG instance shared across both pipeline runs — Qdrant local
    # mode allows only one client instance per process (file lock constraint).
    from retrieval import RAGRetrieval
    rag = RAGRetrieval(use_groq=args.groq)

    results = {}

    if args.mode in ("baseline", "both"):
        results["baseline"] = run_pipeline("baseline", golden, use_groq=args.groq, evaluator=evaluator, rag=rag)
        print_category_breakdown(results["baseline"])

    if args.mode in ("upgraded", "both"):
        results["upgraded"] = run_pipeline("upgraded", golden, use_groq=args.groq, evaluator=evaluator, rag=rag)
        print_category_breakdown(results["upgraded"])

    if args.mode == "both" and "baseline" in results and "upgraded" in results:
        print_comparison_table(results["baseline"], results["upgraded"])

    # Merge with existing results so partial runs are preserved
    existing = {}
    if os.path.exists(RESULTS_PATH):
        with open(RESULTS_PATH) as f:
            existing = json.load(f)
    existing.update(results)
    with open(RESULTS_PATH, "w") as f:
        json.dump(existing, f, indent=2)
    print(f"✅ Results saved → {RESULTS_PATH}")


if __name__ == "__main__":
    main()