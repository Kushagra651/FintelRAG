import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qdrant_manager import QdrantManager
qm = QdrantManager()

searches = [
    ("jpmorgan", "net income"),
    ("jpmorgan", "return on equity"),
    ("palantir",  "net income"),
    ("palantir",  "concentration"),
    ("google",    "antitrust"),
]

for company, term in searches:
    print(f"\n=== [{company}] '{term}' ===")
    offset = None
    found  = 0
    while True:
        results, offset = qm.client.scroll(
            collection_name="financial_docs",
            limit=500, offset=offset,
            with_payload=True, with_vectors=False
        )
        for r in results:
            if r.payload.get("company") == company and term in r.payload.get("text","").lower():
                print(r.payload["text"][:250])
                print("---")
                found += 1
                if found >= 2:
                    break
        if offset is None or found >= 2:
            break