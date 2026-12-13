import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

STORE = Path(__file__).resolve().parents[2] / "vector_store"

STOPWORDS = {
    "the", "a", "an", "of", "in", "on", "at", "to", "is", "was", "were", "are", "and",
    "or", "for", "with", "by", "from", "as", "it", "its", "that", "this", "who", "what",
    "which", "how", "did", "do", "does", "me", "about", "tell",
}


def tokenize(text):
    # Strip accents so "Pérez" matches "Perez"
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


class Retriever:
    """BM25 keyword retriever over the generated F1 documents (standard library only)."""

    def __init__(self, k1=1.5, b=0.75):
        self.docs = json.loads((STORE / "documents.json").read_text(encoding="utf-8"))
        self.by_id = {d["id"]: d for d in self.docs}
        self.k1, self.b = k1, b

        self.doc_tokens = [tokenize(d["text"]) for d in self.docs]
        self.doc_len = [len(t) for t in self.doc_tokens]
        self.avg_len = sum(self.doc_len) / len(self.doc_len)

        self.postings = defaultdict(list)  # term -> [(doc_index, term_frequency)]
        for i, tokens in enumerate(self.doc_tokens):
            for term, tf in Counter(tokens).items():
                self.postings[term].append((i, tf))

        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5))
                    for t, p in self.postings.items()}

    def search(self, query, k=5, doc_type=None):
        scores = defaultdict(float)
        for term in set(tokenize(query)):
            for i, tf in self.postings.get(term, []):
                norm = 1 - self.b + self.b * self.doc_len[i] / self.avg_len
                scores[i] += self.idf[term] * tf * (self.k1 + 1) / (tf + self.k1 * norm)

        ranked = sorted(scores.items(), key=lambda x: -x[1])
        hits = [{**self.docs[i], "score": round(s, 3)} for i, s in ranked
                if doc_type is None or self.docs[i]["type"] == doc_type]
        return hits[:k]

    def get(self, doc_id):
        return self.by_id.get(doc_id)