from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams, SparseVectorParams, SparseIndexParams,
    PointStruct, SparseVector, Filter, FieldCondition, MatchValue, Range
)
from rank_bm25 import BM25Okapi
from typing import List, Dict, Any, Optional
import re
import threading
import uuid

from config import (
    COLLECTION_NAME, QDRANT_PATH, EMBEDDING_DIM,
    SPARSE_VECTOR_NAME, RETRIEVAL_TOP_K
)


class QdrantManager:
    def __init__(self, collection_name: str = COLLECTION_NAME, qdrant_path: str = QDRANT_PATH):
        if qdrant_path == ":memory:":
            self.client = QdrantClient(":memory:")
        else:
            self.client = QdrantClient(path=qdrant_path)
        self.collection_name = collection_name
        self._query_lock = threading.Lock()
        self._setup_collection()

    # ── Collection setup ──────────────────────────────────────────────────────

    def _setup_collection(self):
        # Sparse vector slot declared at collection creation — Qdrant requires
        # this upfront; it cannot be added post-creation without reindexing.
        try:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config={
                    "dense": VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE)
                },
                sparse_vectors_config={
                    SPARSE_VECTOR_NAME: SparseVectorParams(
                        index=SparseIndexParams(on_disk=False)
                    )
                }
            )
            print(f"✅ Collection '{self.collection_name}' created (dense + sparse)")
        except Exception as e:
            print(f"⚠️  Collection already exists or error: {e}")

    # ── BM25 sparse vector builder ────────────────────────────────────────────

    # ── BM25 sparse vector builder ────────────────────────────────────────────

    def init_bm25(self, corpus: List[str]):
        # Fit once at indexing time so IDF is global across all 4,737 chunks —
        # rebuilding per-chunk would be O(n²) and make IDF weights meaningless.
        tokenized = [doc.lower().split() for doc in corpus]
        self._bm25 = BM25Okapi(tokenized)
        self._vocab = {
            token: idx for idx, token in enumerate(
                sorted(set(t for doc in tokenized for t in doc))
            )
        }
        print(f"✅ BM25 fitted — vocab size: {len(self._vocab):,}")

    def build_bm25_sparse_vector(self, text: str, corpus: List[str]) -> SparseVector:
        # Token-level TF-IDF weights — indices are vocabulary positions, values
        # are BM25 weights. This is what Qdrant sparse engine expects, not
        # per-document scores which the old get_scores() was returning.
        if not hasattr(self, '_bm25'):
            self.init_bm25(corpus)  # fallback if called without pre-init

        raw_tokens = text.lower().split()
        tokens = list(raw_tokens)
        for rt in raw_tokens:
            cleaned = re.sub(r"(?:['’]s)+$", "", rt.strip(".,;:!?()[]\"'"))
            if cleaned and cleaned != rt:
                tokens.append(cleaned)
            m_fy = re.fullmatch(r"fy(20\d{2})", cleaned)
            if m_fy:
                tokens.append(m_fy.group(1))
        if not tokens:
            return SparseVector(indices=[], values=[])
        token_scores: Dict[int, float] = {}
        for token in set(tokens):
            if token in self._vocab:
                idx = self._vocab[token]
                idf = self._bm25.idf.get(token, 0.0)
                tf = tokens.count(token) / len(tokens)
                token_scores[idx] = float(idf * tf)

        return SparseVector(
            indices=list(token_scores.keys()),
            values=list(token_scores.values())
        )

    # ── Insert (dense + sparse together) ─────────────────────────────────────

    def insert_documents(self, documents: List[Dict[str, Any]]):
        # Single upsert call per batch — avoids partial-index state if the
        # process crashes mid-batch.
        points = []
        for doc in documents:
            sparse = doc.get("sparse_vector")
            vectors: Dict = {"dense": doc["embedding"]}
            if sparse and sparse.indices:
                vectors[SPARSE_VECTOR_NAME] = sparse

            points.append(
                PointStruct(
                    id=str(uuid.uuid4()),
                    vector=vectors,
                    payload={
                        "text":         doc["text"],
                        "company":      doc.get("company", ""),
                        "section":      doc.get("section", ""),
                        "doc_type":     doc.get("doc_type", ""),
                        "fiscal_year":  doc.get("fiscal_year", ""),
                        "chunk_index":  doc.get("chunk_index", 0),
                        "source_file":  doc.get("source_file", ""),
                        # legacy fields kept so old code paths still resolve
                        "department":   doc.get("department", ""),
                        "created_date": doc.get("created_date", ""),
                        "chunk_id":     doc.get("chunk_id", 0),
                    }
                )
            )

        self.client.upsert(collection_name=self.collection_name, points=points)
        print(f"✅ Inserted {len(points)} chunks")

    # ── Legacy dense-only search (preserved — do not remove) ─────────────────

    def search(
        self,
        query_vector: List[float],
        filters: Optional[Dict[str, Any]] = None,
        limit: int = RETRIEVAL_TOP_K
    ) -> List[Dict[str, Any]]:
        # Original dense-only path — kept as fallback and for RAGAS baseline run.
        qdrant_filter = self._build_filter(filters) if filters else None

        with self._query_lock:
            results = self.client.query_points(
                collection_name=self.collection_name,
                query=query_vector,
                using="dense",
                query_filter=qdrant_filter,
                limit=limit,
                with_payload=True
            )

        return [self._format_result(r) for r in results.points]

    # ── Hybrid search with RRF fusion ─────────────────────────────────────────

    def hybrid_search(
        self,
        query_text: str,
        query_embedding: List[float],
        sparse_vector: SparseVector,
        filters: Optional[Dict[str, Any]] = None,
        top_k: int = RETRIEVAL_TOP_K
    ) -> List[Dict[str, Any]]:
        # Two independent retrieval passes then RRF merge — decouples dense and
        # sparse rankings so neither signal dominates the other.
        qdrant_filter = self._build_filter(filters) if filters else None
        fetch_k = min(top_k * 2, 100)

        with self._query_lock:
            # Dense pass
            dense_hits = self.client.query_points(
                collection_name=self.collection_name,
                query=query_embedding,
                using="dense",
                query_filter=qdrant_filter,
                limit=fetch_k,
                with_payload=True
            ).points

            # Sparse (BM25) pass
            sparse_hits = []
            if sparse_vector and sparse_vector.indices:
                sparse_hits = self.client.query_points(
                    collection_name=self.collection_name,
                    query=sparse_vector,
                    using=SPARSE_VECTOR_NAME,
                    query_filter=qdrant_filter,
                    limit=fetch_k,
                    with_payload=True
                ).points

        return self._rrf_merge(dense_hits, sparse_hits, top_k=top_k)

    def _rrf_merge(self, dense_hits, sparse_hits, top_k: int, k: int = 60) -> List[Dict[str, Any]]:
        # k=60 is the standard constant from Cormack et al. — empirically
        # robust across domains, no need to tune unless you run ablations.
        scores: Dict[str, float] = {}
        payloads: Dict[str, Any] = {}

        for rank, hit in enumerate(dense_hits):
            pid = str(hit.id)
            scores[pid]   = scores.get(pid, 0.0) + 1.0 / (rank + k)
            payloads[pid] = hit

        for rank, hit in enumerate(sparse_hits):
            pid = str(hit.id)
            scores[pid]   = scores.get(pid, 0.0) + 1.0 / (rank + k)
            if pid not in payloads:
                payloads[pid] = hit

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

        output = []
        for pid, rrf_score in ranked:
            doc = self._format_result(payloads[pid])
            doc["rrf_score"] = rrf_score
            output.append(doc)

        return output

    # ── Shared helpers ────────────────────────────────────────────────────────

    def _format_result(self, result) -> Dict[str, Any]:
        p = result.payload
        return {
            "score":       result.score,
            "text":        p.get("text", ""),
            "company":     p.get("company", ""),
            "section":     p.get("section", ""),
            "doc_type":    p.get("doc_type", ""),
            "fiscal_year": p.get("fiscal_year", ""),
            "chunk_index": p.get("chunk_index", 0),
            "source_file": p.get("source_file", ""),
            "department":  p.get("department", ""),
        }

    def _build_filter(self, filters: Dict[str, Any]) -> Optional[Filter]:
        conditions = []

        for key in ("department", "doc_type", "company", "section"):
            val = filters.get(key)
            if not val:
                continue
            if isinstance(val, list):
                conditions.append(FieldCondition(key=key, match=MatchValue(any=val)))
            else:
                conditions.append(FieldCondition(key=key, match=MatchValue(value=val)))

        if filters.get("date_from") or filters.get("date_to"):
            date_range = {}
            if filters.get("date_from"):
                date_range["gte"] = filters["date_from"]
            if filters.get("date_to"):
                date_range["lte"] = filters["date_to"]
            conditions.append(FieldCondition(key="created_date", range=Range(**date_range)))

        return Filter(must=conditions) if conditions else None

    def get_stats(self):
        info = self.client.get_collection(self.collection_name)
        return {"total_points": info.points_count, "vector_size": EMBEDDING_DIM}

    def delete_collection(self):
        try:
            self.client.delete_collection(self.collection_name)
            print(f"✅ Collection '{self.collection_name}' deleted")
        except Exception as e:
            print(f"❌ Error deleting collection: {e}")
