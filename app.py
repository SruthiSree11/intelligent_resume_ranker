import streamlit as st
import sys
from pathlib import Path
import zipfile
import tempfile
import pandas as pd

sys.path.append(str(Path(__file__).parent))

from src.resume_store import ResumeStore
from src.ranking_service import RankingService
from src.parsing import extract_text

st.set_page_config(page_title="Intelligent Resume Ranker", layout="wide")
st.title("🧠 Intelligent Resume Ranker")

@st.cache_resource
def load_store():
    return ResumeStore()

@st.cache_resource
def load_ranker():
    return RankingService()

store = load_store()
ranker = load_ranker()

# ---------------- Session ----------------

if "session_resume_ids" not in st.session_state:
    st.session_state.session_resume_ids = []

if st.button("Reset Session"):
    st.session_state.session_resume_ids = []
    st.success("Session reset.")

# ---------------- Upload resumes ----------------

st.header("Upload Resumes")
uploaded = st.file_uploader("Upload PDF resumes or ZIP", type=["pdf", "zip"], accept_multiple_files=True)

if uploaded:
    with st.spinner("Processing resumes..."):
        for file in uploaded:
            if file.name.endswith(".zip"):
                with zipfile.ZipFile(file) as z:
                    for name in z.namelist():
                        if name.endswith(".pdf"):
                            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                                tmp.write(z.read(name))
                                rid = store.add_resume(tmp.name, original_name=name)
                                if rid is not None:
                                    st.session_state.session_resume_ids.append(rid)
            else:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(file.read())
                    rid = store.add_resume(tmp.name, original_name=file.name)
                    if rid is not None:
                        st.session_state.session_resume_ids.append(rid)

    st.session_state.session_resume_ids = list(set(st.session_state.session_resume_ids))
    st.success(f"Processed {len(st.session_state.session_resume_ids)} resumes.")

# ---------------- Upload JD ----------------

st.header("Upload Job Description")
jd_file = st.file_uploader("Upload JD (PDF or TXT)", type=["pdf", "txt"])
jd_text = ""

if jd_file:
    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(jd_file.name).suffix) as tmp:
        tmp.write(jd_file.read())
        jd_text = extract_text(tmp.name) if jd_file.name.endswith(".pdf") else Path(tmp.name).read_text()

jd_text = st.text_area("Or paste JD text", value=jd_text, height=200)

# ---------------- Ranking ----------------

st.header("Ranking")

if st.button("Rank Resumes") and jd_text.strip():
    results = ranker.rank(jd_text, st.session_state.session_resume_ids)

    if not results:
        st.warning("No resumes to rank.")
    else:
        for r in results:
            with st.expander(
                f"{r['filename']} — Final {r['final_score']:.3f} "
                f"(Sim {r['similarity']:.3f}, Skill {r['skill_score']:.2f})"
            ):
                if r["skills"]:
                    st.markdown("**Matched semantic phrases:**")
                    for jd_s, res_s, sim in r["skills"][:10]:
                        st.write(f"• `{jd_s}` ↔ `{res_s}` ({sim:.2f})")
                else:
                    st.write("No strong semantic matches.")

                resume_text = (Path("data/resumes") / f"{r['id']}.txt").read_text(encoding="utf-8", errors="ignore")
                st.markdown("---")
                st.text(resume_text[:2000])

st.write("Session resume IDs:", st.session_state.session_resume_ids)
