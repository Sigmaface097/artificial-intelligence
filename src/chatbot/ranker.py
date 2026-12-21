"""Ранжировщик кандидатов-ответов: линейная модель с нормировкой признаков, обучение перцептроном."""
import json
import math

from .tokenizer import END_PUNCT, tokenize, words

GREETINGS = {"hi", "hello", "hey", "привет", "здравствуй", "здорово", "хай", "приветик"}

# Ограничения на знак веса: доменное знание, а не подгонка.
# Релевантность и завершённость не могут вредить, повторы и пересказ — не могут помогать.
# Веса этих признаков задаются вручную и не обучаются:
# релевантность — основной сигнал, ранжировщик лишь корректирует его.
FROZEN = {"bm25": 0.5, "topic_hit": 0.15}

CONSTRAINTS = {
    "bm25": (0.02, None),
    "topic_hit": (0.0, None),
    "ends_punct": (0.0, None),
    "idf_coverage": (0.0, None),
    "echo": (None, -0.02),
    "repetition": (None, 0.0),
    "word_freq": (None, 0.0),
}

FEATURES = [
    "bm25",            # тематическая близость к реплике пользователя
    "lm_per_token",    # естественность по языковой модели
    "coverage",        # доля слов запроса, покрытых ответом
    "idf_coverage",    # то же с весами по редкости слов
    "topic_hit",       # самое редкое общее слово (есть ли попадание в тему)
    "echo",            # ответ пересказывает вопрос (штраф)
    "len_ratio",       # сопоставимость длины
    "len_cand",        # абсолютная длина ответа
    "repetition",      # повторы внутри ответа (штраф)
    "ends_punct",      # завершённость
    "q_mismatch",      # на вопрос отвечают, а не переспрашивают
    "greeting_match",  # приветствие к приветствию
    "word_freq",       # насколько обычные слова (защита от абракадабры)
]


def featurize(query, cand, lm, bm25_score=0.0, index=None):
    q_words = words(query)
    c_words = words(cand)
    c_tokens = tokenize(cand)
    n = len(FEATURES)
    if not c_words:
        return [0.0] * n
    q_set, c_set = set(q_words), set(c_words)
    inter = q_set & c_set

    lp = lm.logprob(c_tokens) / max(len(c_tokens), 1) if lm is not None else 0.0
    jaccard = len(inter) / max(len(q_set | c_set), 1)

    if index is not None:
        idf = index.idf
        q_mass = sum(idf.get(w, 0.0) for w in q_set) or 1.0
        idf_cov = sum(idf.get(w, 0.0) for w in inter) / q_mass
        topic_hit = max((idf.get(w, 0.0) for w in inter), default=0.0)
        word_freq = sum(idf.get(w, 12.0) for w in c_set) / len(c_set)
    else:
        idf_cov = topic_hit = 0.0
        word_freq = 0.0

    return [
        bm25_score,
        lp,
        len(inter) / max(len(q_set), 1),
        idf_cov,
        topic_hit,
        max(len(inter) / len(c_set), 1.0 if jaccard > 0.6 else 0.0),
        min(len(c_words), len(q_words)) / max(len(c_words), len(q_words), 1),
        len(c_words) / 20.0,
        1.0 - len(c_set) / len(c_words),
        1.0 if c_tokens and c_tokens[-1] in END_PUNCT else 0.0,
        (1.0 if "?" in query else 0.0) * (0.0 if "?" in cand else 1.0),
        1.0 if (q_set & GREETINGS) and (c_set & GREETINGS) else 0.0,
        word_freq,
    ]


class Ranker:
    def __init__(self):
        self.w = [0.0] * len(FEATURES)
        self.mean = [0.0] * len(FEATURES)
        self.std = [1.0] * len(FEATURES)
        self.trained = False

    def _scale(self, feats):
        return [(f - m) / (s if s > 1e-9 else 1.0) for f, m, s in zip(feats, self.mean, self.std)]

    def score(self, feats):
        return sum(wi * fi for wi, fi in zip(self.w, self._scale(feats)))

    def train(self, examples, epochs=12, lr=0.05, margin=0.1, decay=0.002):
        """examples: [(pos_feats, [neg_feats, ...]), ...] — перцептрон по нормированным признакам."""
        all_feats = [p for p, _ in examples] + [n for _, negs in examples for n in negs]
        if not all_feats:
            return self
        d = len(FEATURES)
        m = len(all_feats)
        self.mean = [sum(f[i] for f in all_feats) / m for i in range(d)]
        self.std = [
            math.sqrt(sum((f[i] - self.mean[i]) ** 2 for f in all_feats) / m) or 1.0
            for i in range(d)
        ]
        for i, name in enumerate(FEATURES):
            if name in FROZEN:
                self.w[i] = FROZEN[name]
        frozen = {i for i, name in enumerate(FEATURES) if name in FROZEN}
        scaled = [([self._scale(p)], [self._scale(n) for n in negs]) for p, negs in examples]
        for epoch in range(epochs):
            rate = lr / (1 + 0.5 * epoch)
            for pos, negs in scaled:
                pos = pos[0]
                if not negs:
                    continue
                best_neg = max(negs, key=self.score)
                if self.score(best_neg) > self.score(pos) - margin:
                    for i in range(d):
                        if i in frozen:
                            continue
                        self.w[i] += rate * (pos[i] - best_neg[i]) - decay * self.w[i]
                    self._project()
        self._project()
        self.trained = True
        return self

    def _project(self):
        for i, name in enumerate(FEATURES):
            if name in FROZEN:
                self.w[i] = FROZEN[name]
                continue
            lo, hi = CONSTRAINTS.get(name, (None, None))
            if lo is not None and self.w[i] < lo:
                self.w[i] = lo
            if hi is not None and self.w[i] > hi:
                self.w[i] = hi

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"features": FEATURES, "weights": self.w,
                       "mean": self.mean, "std": self.std}, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            state = json.load(f)
        r = cls()
        r.w = state["weights"]
        r.mean = state.get("mean", [0.0] * len(FEATURES))
        r.std = state.get("std", [1.0] * len(FEATURES))
        r.trained = True
        return r

    def explain(self, feats):
        return {name: round(w * f, 3)
                for name, w, f in zip(FEATURES, self.w, self._scale(feats)) if abs(w * f) > 1e-3}
