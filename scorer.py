"""
Local Embedding Scorer

Uses sentence-transformers for semantic similarity (FREE!)
"""

import numpy as np
from typing import List


class LocalEmbeddingScorer:
    """
    Local semantic similarity scorer.

    Benefits:
    - No API costs
    - Runs offline
    - Fast inference
    - Privacy-preserving
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self._model = None
        self._embedding_dim = 384

    @property
    def model(self):
        """Lazy-load the model."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def encode(self, texts: List[str]) -> np.ndarray:
        """Encode texts to embeddings."""
        return self.model.encode(texts, convert_to_numpy=True)

    def cosine_similarity(self, text1: str, text2: str) -> float:
        """
        Calculate cosine similarity between two texts.

        Returns:
            Similarity score from 0 to 1
        """
        embeddings = self.encode([text1, text2])
        return self._cosine_sim(embeddings[0], embeddings[1])

    def batch_similarity(
        self,
        predictions: List[str],
        ground_truths: List[str],
    ) -> List[float]:
        """Calculate similarity for multiple pairs."""
        all_texts = predictions + ground_truths
        embeddings = self.encode(all_texts)

        pred_embeddings = embeddings[: len(predictions)]
        truth_embeddings = embeddings[len(predictions) :]

        return [
            float(self._cosine_sim(p, t))
            for p, t in zip(pred_embeddings, truth_embeddings)
        ]

    @staticmethod
    def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
        """Calculate cosine similarity between two vectors."""
        dot_product = np.dot(a, b)
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)

        if norm_a == 0 or norm_b == 0:
            return 0.0

        return float(dot_product / (norm_a * norm_b))
