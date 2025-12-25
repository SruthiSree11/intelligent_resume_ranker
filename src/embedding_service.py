from sentence_transformers import SentenceTransformer
import numpy as np
from .config import EMBED_MODEL_NAME

class EmbeddingService:
    def __init__(self):
        self.model = SentenceTransformer(EMBED_MODEL_NAME)

    def embed(self, texts):
        vecs = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
