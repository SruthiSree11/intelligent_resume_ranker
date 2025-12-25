import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from pathlib import Path

from .embedding_service import EmbeddingService
from .skill_service import SkillService
from .config import META_PATH, RESUME_DIR, EMBEDDING_DIR


class RankingService:
    def __init__(self):
        self.embedder = EmbeddingService()
        self.skill_service = SkillService(self.embedder)
        self.meta = pd.read_csv(META_PATH)

    def rank(self, jd_text: str, resume_ids: list[int]):
        jd_vec = self.embedder.embed([jd_text])[0].reshape(1, -1)

        results = []

        for rid in resume_ids:
            emb_path = EMBEDDING_DIR / f"{rid}.npy"
            text_path = RESUME_DIR / f"{rid}.txt"

            if not emb_path.exists() or not text_path.exists():
                continue

            res_vec = np.load(emb_path).reshape(1, -1)
            similarity = float(cosine_similarity(jd_vec, res_vec)[0][0])

            resume_text = text_path.read_text(encoding="utf-8", errors="ignore")
            skill_score, matches = self.skill_service.semantic_match(jd_text, resume_text)

            final_score = 0.7 * similarity + 0.3 * skill_score

            row = self.meta[self.meta["id"] == rid].iloc[0]

            results.append({
                "id": rid,
                "filename": row["filename"],
                "similarity": similarity,
                "skill_score": skill_score,
                "final_score": final_score,
                "skills": matches
            })

        return sorted(results, key=lambda x: x["final_score"], reverse=True)
