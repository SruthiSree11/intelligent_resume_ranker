


#  Intelligent Resume Ranking System

An end-to-end NLP system that semantically ranks resumes against a job description using a Transformer-based embedding model, enabling recruiters to identify the most relevant candidates beyond simple keyword matching.

---

##  Problem Statement

Traditional resume screening relies heavily on keyword matching, which fails to capture semantic relevance and contextual fit between a candidate's resume and a job description.

This project solves that by:

* Representing resumes and job descriptions as dense semantic vectors using a domain-tuned Transformer model.
* Ranking resumes using cosine similarity on semantic embeddings.
* Providing explainability by highlighting semantically matched skill phrases.
* Offering an interactive UI for uploading documents and viewing ranked results.

---

##  Features

* Upload multiple resumes (PDF or ZIP)
* Upload or paste a job description (PDF or text)
* Semantic ranking using Transformer embeddings
* Cosine similarity based relevance scoring
* Skill phrase extraction and semantic matching
* Explainable output showing matched skill phrases
* Interactive Streamlit UI
* No labeled dataset required

---

##  Architecture

```
User → Upload Resumes & JD
       ↓
Text Extraction (PDF → Text)
       ↓
Sentence Transformer Embeddings
       ↓
Cosine Similarity Matching
       ↓
Skill Phrase Semantic Matching
       ↓
Final Ranking + Explainability
       ↓
Streamlit UI Display
```

---

## 🛠️ Tech Stack

| Category        | Tools                                           |
| --------------- | ----------------------------------------------- |
| Programming     | Python                                          |
| NLP Model       | Sentence Transformers                           |
| Embedding Model | `anass1209/resume-job-matcher-all-MiniLM-L6-v2` |
| Similarity      | Cosine Similarity                               |
| Skill Matching  | SpaCy + Embedding Similarity                    |
| UI              | Streamlit                                       |
| PDF Parsing     | pdfplumber                                      |
| Data            | Local file system                               |

---

##  Project Structure

```
intelligent_resume_ranker/
│
├── app.py
├── requirements.txt
├── README.md
│
├── data/
│   ├── resumes/
│   └── metadata.csv
│
├── src/
│   ├── config.py
│   ├── embedding_service.py
│   ├── resume_store.py
│   ├── ranking_service.py
│   ├── skill_service.py
│   ├── parsing.py
│   └── __init__.py
```

---

##  Installation

```bash
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

---

##  Run the App

```bash
streamlit run app.py
```

---

##  Ranking Logic

### Semantic Similarity

Resumes and the job description are embedded into vectors using a Transformer model.

Cosine similarity measures semantic closeness:

```
similarity = cosine(embed(JD), embed(resume))
```

---

### Skill Matching

Skill phrases are extracted using SpaCy noun-chunks and semantically matched using embedding similarity.

---

### Final Score

```
final_score = 0.8 × semantic_similarity + 0.2 × skill_match_score
```

This balances overall semantic fit with explicit skill alignment.

---

##  Explainability

For each ranked resume, the system shows:

* Semantic similarity score
* Skill match score
* List of semantically matched phrases
* Preview of resume content

This makes the ranking transparent and trustworthy.

---

##  Future Improvements

* Collect recruiter feedback and train a learning-to-rank model.
* Bias and fairness analysis.
* Multi-language resume support.
* Large-scale indexing (FAISS) for enterprise usage.
* ATS integration.

---

