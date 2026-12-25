from typing import List

from sentence_transformers import SentenceTransformer

from config import EMBEDDING_MODEL


class EmbeddingGenerator:
    def __init__(self, model: str = EMBEDDING_MODEL):
        hf_model = "nomic-ai/nomic-embed-text-v1.5" if model == "nomic-embed-text" else model
        self.model_name = hf_model
        self.model = SentenceTransformer(hf_model, device="cpu", trust_remote_code=True)

    def generate_embedding(self, text: str) -> List[float]:
        """Generate embedding for a single text."""
        vec = self.model.encode(text, normalize_embeddings=True)
        return vec.tolist()

    def generate_embeddings_batch(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for a batch of texts."""
        if not texts:
            return []
        vecs = self.model.encode(texts, batch_size=32, normalize_embeddings=True)
        return vecs.tolist()


if __name__ == "__main__":
    embedder = EmbeddingGenerator()
    test_text = "This is a test document about financial 10-K filings."
    embedding = embedder.generate_embedding(test_text)
    print(f"Embedding dimension: {len(embedding)}")
