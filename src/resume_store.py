import hashlib
import pandas as pd
from pathlib import Path

from .config import RESUME_DIR, EMBEDDING_DIR, META_PATH
from .parsing import extract_text
from .embedding_service import EmbeddingService


class ResumeStore:
    def __init__(self):
        RESUME_DIR.mkdir(parents=True, exist_ok=True)
        EMBEDDING_DIR.mkdir(parents=True, exist_ok=True)

        self.embedder = EmbeddingService()

        if META_PATH.exists() and META_PATH.stat().st_size > 0:
            self.meta = pd.read_csv(META_PATH)
        else:
            self.meta = pd.DataFrame(columns=["id", "filename", "hash"])
            self.meta.to_csv(META_PATH, index=False)

    def _hash(self, text: str) -> str:
        normalized = " ".join(text.split())
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()

    def add_resume(self, file_path: str, original_name: str) -> int | None:
        text = extract_text(file_path)

        if not text or not text.strip():
            print(f"[WARN] Could not extract text from {original_name}, skipping.")
            return None

        h = self._hash(text)

        if h in self.meta["hash"].values:
            existing_id = int(self.meta[self.meta["hash"] == h].iloc[0]["id"])
            return existing_id

        resume_id = len(self.meta)

        emb = self.embedder.embed([text])[0]

        import numpy as np
        np.save(EMBEDDING_DIR / f"{resume_id}.npy", emb)

        with open(RESUME_DIR / f"{resume_id}.txt", "w", encoding="utf-8", errors="ignore") as f:
            f.write(text)

        self.meta.loc[len(self.meta)] = [resume_id, original_name, h]
        self.meta.to_csv(META_PATH, index=False)

        return resume_id
