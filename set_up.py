# set_up.py — one-shot indexing script.
# Wipe qdrant_data/, run once, then start the app.
# BM25 corpus persisted to disk so app startup never re-scrolls Qdrant.

import os
import pickle
import shutil

from config import QDRANT_PATH, COLLECTION_NAME, DATA_DIR, BM25_CORPUS_PATH
from document_processor import DocumentProcessor
from embeddings import EmbeddingGenerator
from qdrant_manager import QdrantManager

BATCH_SIZE = 50  # upsert in batches to avoid memory spikes


def main():
    # ── 1. Wipe old index ─────────────────────────────────────────────────────
    if os.path.exists(QDRANT_PATH):
        shutil.rmtree(QDRANT_PATH)
        print(f"🗑️  Wiped {QDRANT_PATH}")

    if os.path.exists(BM25_CORPUS_PATH):
        os.remove(BM25_CORPUS_PATH)
        print(f"🗑️  Wiped {BM25_CORPUS_PATH}")

    # ── 2. Extract + section-chunk all 10-K PDFs ──────────────────────────────
    processor = DocumentProcessor()
    chunks    = processor.process_tenk_documents(DATA_DIR)
    print(f"\n📄 {len(chunks)} chunks ready for indexing")

    # ── 3. Build global BM25 corpus + persist to disk ─────────────────────────
    # Pickle avoids re-scrolling 4,737 Qdrant points on every app startup —
    # startup goes from 200s+ scroll to <1s pickle load.
    corpus = [c["text"] for c in chunks]
    with open(BM25_CORPUS_PATH, "wb") as f:
        pickle.dump(corpus, f)
    print(f"💾 BM25 corpus saved → {BM25_CORPUS_PATH} ({len(corpus)} texts)")

    # ── 4. Init Qdrant + fit BM25 once ────────────────────────────────────────
    embedder = EmbeddingGenerator()
    qm       = QdrantManager(collection_name=COLLECTION_NAME)
    qm.init_bm25(corpus)  # fits vocab once; reused across all batch calls below

    # ── 5. Embed + upsert in batches ──────────────────────────────────────────
    total = len(chunks)
    for batch_start in range(0, total, BATCH_SIZE):
        batch = chunks[batch_start: batch_start + BATCH_SIZE]
        docs  = []

        for chunk in batch:
            embedding     = embedder.generate_embedding(chunk["text"])
            sparse_vector = qm.build_bm25_sparse_vector(chunk["text"], corpus)
            docs.append({
                **chunk,
                "embedding":     embedding,
                "sparse_vector": sparse_vector,
            })

        qm.insert_documents(docs)
        print(f"  indexed {min(batch_start + BATCH_SIZE, total)}/{total}")

    stats = qm.get_stats()
    print(f"\n✅ Indexing complete — {stats['total_points']} points in '{COLLECTION_NAME}'")
    print(f"✅ BM25 corpus cached at {BM25_CORPUS_PATH}")
    print(f"\nNext: streamlit run app.py")


if __name__ == "__main__":
    main()