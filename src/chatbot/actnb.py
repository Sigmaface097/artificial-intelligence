"""Наивный байесовский классификатор речевого акта (inform / question / directive / commissive).

Классика: мультиномиальный NB по словам. Обучается за один проход, весит десятки килобайт.
"""
import json
import math
from collections import Counter, defaultdict

from .tokenizer import words

ACT_NAMES = {1: "inform", 2: "question", 3: "directive", 4: "commissive"}


class ActClassifier:
    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.counts = defaultdict(Counter)
        self.priors = Counter()
        self.vocab = set()
        self.classes = []

    def train(self, samples):
        """samples: [(text, act_int), ...]"""
        for text, act in samples:
            self.priors[act] += 1
            for w in set(words(text)):
                self.counts[act][w] += 1
                self.vocab.add(w)
        self.classes = sorted(self.priors)
        return self

    def predict(self, text):
        toks = words(text)
        best, best_lp = 0, -1e18
        total_docs = sum(self.priors.values())
        V = max(len(self.vocab), 1)
        for act in self.classes:
            lp = math.log(self.priors[act] / total_docs)
            denom = sum(self.counts[act].values()) + self.alpha * V
            for w in toks:
                c = self.counts[act].get(w, 0)
                lp += math.log((c + self.alpha) / denom)
            if lp > best_lp:
                best, best_lp = act, lp
        return best

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"alpha": self.alpha, "priors": self.priors,
                       "counts": {str(k): dict(v) for k, v in self.counts.items()}}, f)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            state = json.load(f)
        obj = cls(alpha=state["alpha"])
        obj.priors = Counter({int(k): v for k, v in state["priors"].items()})
        obj.counts = defaultdict(Counter, {int(k): Counter(v) for k, v in state["counts"].items()})
        obj.classes = sorted(obj.priors)
        obj.vocab = {w for c in obj.counts.values() for w in c}
        return obj
