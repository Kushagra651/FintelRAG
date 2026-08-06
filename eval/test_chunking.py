import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qdrant_manager import QdrantManager
qm = QdrantManager()
# Pull any chunk text, pass dummy corpus
sv = qm.build_bm25_sparse_vector("goodwill impairment revenue", ["goodwill impairment revenue", "other text"])
print(sv.indices[:5], sv.values[:5])
# Expect: token-position integers, float weights — NOT sequential 0,1,2,3


results = qm.client.scroll("financial_docs", limit=1, with_payload=True)
print(results[0][0].payload["text"][:100])
# Expect: "Company: PALANTIR | Section: MDA | Filing: 10-K"