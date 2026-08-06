import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from retrieval import RAGRetrieval

rag = RAGRetrieval(use_groq=True)

questions = [
    ("palantir",   "What was Palantir total revenue in FY2024?"),
    ("palantir",   "What was Palantir US commercial revenue growth in FY2024?"),
    ("apple",      "What was Apple services revenue in FY2024?"),
    ("microsoft",  "What was Microsoft total cloud revenue in FY2025?"),
    ("jpmorgan",   "What was JP Morgan net income in FY2024?"),
    ("palantir",   "What are Palantir key business concentration risks?"),
    ("microsoft",  "What AI-related risks did Microsoft identify in their 10-K?"),
    ("jpmorgan",   "What cybersecurity risks did JP Morgan disclose in their 10-K?"),
    ("google",     "What regulatory risks did Google highlight in their 10-K?"),
    ("apple",      "What macroeconomic risks did Apple disclose in their annual filing?"),
    ("palantir",   "What was Palantir net income margin in FY2024?"),
    ("microsoft",  "What was Microsoft earnings per share in FY2025?"),
    ("google",     "What was Google operating income in their most recent fiscal year?"),
    ("apple",      "What was Apple gross margin in FY2024?"),
    ("jpmorgan",   "What was JP Morgan return on equity in FY2024?"),
]

results = []
for company, q in questions:
    print(f"Running: {q[:60]}...")
    result = rag.query_with_decomposition(question=q, top_k=8)
    answer = result["answer"]
    print(f"  -> {answer[:100]}")
    results.append({"question": q, "company": company, "answer": answer})

with open("eval/ground_truth_raw.json", "w") as f:
    json.dump(results, f, indent=2)
print("Saved to eval/ground_truth_raw.json")