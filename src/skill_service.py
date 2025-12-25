import spacy
from sklearn.metrics.pairwise import cosine_similarity

nlp = spacy.load("en_core_web_sm")

class SkillService:
    def __init__(self, embedder):
        self.embedder = embedder

    def extract_phrases(self, text):
        doc = nlp(text)
        return list({chunk.text.lower().strip() for chunk in doc.noun_chunks if 2 <= len(chunk.text) <= 50})

    def semantic_match(self, jd_text, resume_text, threshold=0.75):
        jd_phrases = self.extract_phrases(jd_text)
        res_phrases = self.extract_phrases(resume_text)

        if not jd_phrases or not res_phrases:
            return 0.0, []

        jd_vecs = self.embedder.embed(jd_phrases)
        res_vecs = self.embedder.embed(res_phrases)

        matches = []

        for i, jv in enumerate(jd_vecs):
            for k, rv in enumerate(res_vecs):
                sim = cosine_similarity([jv], [rv])[0][0]
                if sim >= threshold:
                    matches.append((jd_phrases[i], res_phrases[k], sim))

        score = len(matches) / max(len(jd_phrases), 1)
        return score, matches
