"""Поиск подходящего ответа по корпусу: BM25-индекс (классическая информационная модель)."""
import math
import pickle
from collections import Counter, defaultdict

from .tokenizer import words


class BM25Index:
    def __init__(self, k1=1.5, b=0.75, stopword_ratio=0.12):
        self.k1 = k1
        self.b = b
        self.stopword_ratio = stopword_ratio
        self.docs = []          # тексты ответов
        self.doc_ctx = []       # реплика-контекст, на которую этот ответ был ответом
        self.doc_len = []
        self.avdl = 0.0
        self.idf = {}
        self.stopwords = set()
        self.inverted = defaultdict(list)  # слово -> [(doc_id, tf)]

    def build(self, pairs, min_len=2, max_len=80):
        seen = set()
        doc_words = []
        for ctx, resp in pairs:
            toks = words(resp)
            if not (min_len <= len(toks) <= max_len):
                continue
            key = " ".join(toks)
            if key in seen:            # дедупликация одинаковых ответов
                continue
            seen.add(key)
            doc_id = len(self.docs)
            self.docs.append(resp)
            self.doc_ctx.append(ctx)
            self.doc_len.append(len(toks))
            doc_words.append(Counter(toks))
        self.avdl = sum(self.doc_len) / max(len(self.doc_len), 1)
        df = Counter()
        for counter in doc_words:
            for w in counter:
                df[w] += 1
        n = len(self.docs)
        self.idf = {w: math.log(1 + (n - d + 0.5) / (d + 0.5)) for w, d in df.items()}
        # слишком частые слова (артикли, «the», «i») не несут темы и замедляют поиск
        limit = max(100.0, self.stopword_ratio * n)
        self.stopwords = {w for w, d in df.items() if d > limit}
        for doc_id, counter in enumerate(doc_words):
            for w, tf in counter.items():
                self.inverted[w].append((doc_id, tf))
        return self

    def _terms(self, toks):
        return [w for w in toks if w not in self.stopwords and w in self.idf]

    def search(self, query, k=30, exclude=None):
        toks = self._terms(words(query))
        if not toks:
            return []
        q = Counter(toks)
        scores = defaultdict(float)
        for w, qt in q.items():
            posting = self.inverted.get(w)
            if not posting:
                continue
            idf = self.idf.get(w, 0.0)
            for doc_id, tf in posting:
                dl = self.doc_len[doc_id]
                denom = tf + self.k1 * (1 - self.b + self.b * dl / self.avdl)
                scores[doc_id] += idf * (tf * (self.k1 + 1) / denom) * min(qt, 3)
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])
        if exclude is not None:
            ranked = [(d, s) for d, s in ranked if d != exclude]
        return [(s, d) for d, s in ranked[:k]]

    def score_text(self, query, text):
        """BM25 произвольного текста (в том числе сгенерированного) относительно запроса."""
        qtoks = Counter(self._terms(words(query)))
        if not qtoks:
            return 0.0
        doc = Counter(words(text))
        dl = sum(doc.values()) or 1
        score = 0.0
        for w, qtf in qtoks.items():
            tf = doc.get(w, 0)
            if not tf:
                continue
            denom = tf + self.k1 * (1 - self.b + self.b * dl / self.avdl)
            score += self.idf.get(w, 0.0) * (tf * (self.k1 + 1) / denom) * min(qtf, 3)
        return score

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump({"k1": self.k1, "b": self.b, "stopword_ratio": self.stopword_ratio,
                         "docs": self.docs, "doc_ctx": self.doc_ctx, "doc_len": self.doc_len,
                         "avdl": self.avdl, "idf": self.idf, "stopwords": self.stopwords,
                         "inverted": dict(self.inverted)}, f, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path):
        with open(path, "rb") as f:
            state = pickle.load(f)
        idx = cls(k1=state["k1"], b=state["b"], stopword_ratio=state.get("stopword_ratio", 0.12))
        idx.docs = state["docs"]
        idx.doc_ctx = state["doc_ctx"]
        idx.doc_len = state["doc_len"]
        idx.avdl = state["avdl"]
        idx.idf = state["idf"]
        idx.stopwords = state["stopwords"]
        idx.inverted = defaultdict(list, state["inverted"])
        return idx

    def stats(self):
        return {"responses": len(self.docs), "vocabulary": len(self.inverted),
                "stopwords": len(self.stopwords), "avg_len": round(self.avdl, 2)}
