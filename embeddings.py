import json
import urllib.request
from typing import List

import ollama

from config import EMBEDDING_MODEL, OLLAMA_BASE_URL


class EmbeddingGenerator:
    def __init__(self, model: str = EMBEDDING_MODEL):
        self.model = model
        self._verify_model()

    def _verify_model(self):
        """Check if model is available in Ollama"""
        try:
            ollama.embeddings(model=self.model, prompt="test")
            print(f"✅ Embedding model '{self.model}' is ready")
        except Exception as e:
            print(f"❌ Error: Model '{self.model}' not found")
            print(f"Run: ollama pull {self.model}")
            raise e

    def generate_embedding(self, text: str) -> List[float]:
        """Generate embedding for a single text"""
        try:
            response = ollama.embeddings(
                model=self.model,
                prompt=text,
            )
            return response["embedding"]
        except Exception as e:
            print(f"Error generating embedding: {e}")
            raise

    def generate_embeddings_batch(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for a batch of texts using Ollama /api/embed with per-item fallback."""
        if not texts:
            return []

        try:
            if hasattr(ollama, "embed"):
                res = ollama.embed(model=self.model, input=texts)
                embs = res.get("embeddings") if isinstance(res, dict) else getattr(res, "embeddings", None)
                if embs and len(embs) == len(texts):
                    return list(embs)
            else:
                payload = json.dumps({"model": self.model, "input": texts}).encode("utf-8")
                req = urllib.request.Request(
                    f"{OLLAMA_BASE_URL.rstrip('/')}/api/embed",
                    data=payload,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=120) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                embs = data.get("embeddings")
                if embs and len(embs) == len(texts):
                    return embs
        except Exception:
            pass

        embeddings = []
        for text in texts:
            embeddings.append(self.generate_embedding(text))
        return embeddings


if __name__ == "__main__":
    embedder = EmbeddingGenerator()
    test_text = "This is a test document about financial 10-K filings."
    embedding = embedder.generate_embedding(test_text)
    print(f"✅ Embedding dimension: {len(embedding)}")
