from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
RESUME_DIR = DATA_DIR / "resumes"
EMBEDDING_DIR = DATA_DIR / "embeddings"
FAISS_DIR = DATA_DIR / "faiss_index"
META_PATH = DATA_DIR / "metadata.csv"

EMBED_MODEL_NAME = "anass1209/resume-job-matcher-all-MiniLM-L6-v2"
TOP_K = 10
