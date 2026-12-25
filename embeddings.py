from typing import List

from fastembed import TextEmbedding

from config import EMBEDDING_MODEL


class EmbeddingGenerator:
    def __init__(self, model: str = EMBEDDING_MODEL):
        hf_model = "nomic-ai/nomic-embed-text-v1.5" if model == "nomic-embed-text" else model
        self.model_name = hf_model
        self.model = TextEmbedding(model_name=hf_model)

    def generate_embedding(self, text: str) -> List[float]:
        """Generate embedding for a single text."""
        vec = next(self.model.embed([text]))
        return vec.tolist()

    def generate_embeddings_batch(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for a batch of texts."""
        if not texts:
            return []
        return [v.tolist() for v in self.model.embed(texts, batch_size=32)]


if __name__ == "__main__":
    embedder = EmbeddingGenerator()
    test_text = "This is a test document about financial 10-K filings."
    embedding = embedder.generate_embedding(test_text)
    print(f"Embedding dimension: {len(embedding)}")
