"""N-граммная языковая модель (триграммы, интерполированное абсолютное сглаживание).

Не нейросеть: только счётчики, формулы сглаживания и выборка.
Обучение — один проход по корпусу, быстрый на CPU.
"""
import math
import pickle
import random
from collections import Counter, defaultdict

BOS = "<s>"
EOS = "</s>"
UNK = "<unk>"


class NGramLM:
    def __init__(self, order=3, discount=0.75, min_count_tri=2, min_count_bi=1):
        self.order = order
        self.D = discount
        self.min_count_tri = min_count_tri
        self.min_count_bi = min_count_bi
        self.uni = Counter()
        self.bi = {}
        self.tri = {}
        self.bi_total = {}
        self.tri_total = {}
        self.total = 0
        self.V = 0
        self._seed_index = None

    # ---------- обучение ----------
    def train(self, sentences):
        uni = Counter()
        bi = defaultdict(Counter)
        tri = defaultdict(Counter)
        for sent in sentences:
            toks = [BOS, BOS] + list(sent) + [EOS]
            for i in range(2, len(toks)):
                w = toks[i]
                uni[w] += 1
                bi[(toks[i - 1],)][w] += 1
                tri[(toks[i - 2], toks[i - 1])][w] += 1
        self.uni = uni
        self.total = sum(uni.values())
        self.V = len(uni) + 1  # +1 за <unk>

        kept_bi = {}
        for key, counter in bi.items():
            pruned = {w: c for w, c in counter.items() if c >= self.min_count_bi}
            if pruned:
                kept_bi[key] = pruned
        self.bi = kept_bi
        self.bi_total = {k: sum(v.values()) for k, v in kept_bi.items()}

        kept_tri = {}
        for key, counter in tri.items():
            pruned = {w: c for w, c in counter.items() if c >= self.min_count_tri}
            if pruned:
                kept_tri[key] = pruned
        self.tri = kept_tri
        self.tri_total = {k: sum(v.values()) for k, v in kept_tri.items()}
        self._seed_index = None
        del bi, tri
        return self

    # ---------- вероятности ----------
    def _p_uni(self, w):
        c = self.uni.get(w, 0)
        base = max(c - self.D, 0.0) / self.total
        return base + (self.D * self.V) / self.total / self.V

    def prob(self, w, h1=None, h2=None):
        p = self._p_uni(w)
        if h1 is not None:
            key = (h1,)
            tot = self.bi_total.get(key)
            if tot:
                counter = self.bi.get(key, {})
                c = counter.get(w, 0)
                lam = self.D * len(counter) / tot
                p = max(c - self.D, 0.0) / tot + lam * p
        if h1 is not None and h2 is not None:
            key2 = (h2, h1)
            tot2 = self.tri_total.get(key2)
            if tot2:
                counter = self.tri.get(key2, {})
                c = counter.get(w, 0)
                lam2 = self.D * len(counter) / tot2
                p = max(c - self.D, 0.0) / tot2 + lam2 * p
        return p

    def logprob(self, tokens, with_context=True):
        toks = ([BOS, BOS] if with_context else []) + list(tokens) + [EOS]
        lp = 0.0
        for i in range(2, len(toks)):
            h1 = toks[i - 1]
            h2 = toks[i - 2]
            p = self.prob(toks[i], h1 if with_context else None, h2 if with_context else None)
            lp += math.log(max(p, 1e-12))
        return lp

    def perplexity(self, sentences):
        n_tokens = 0
        total_lp = 0.0
        for sent in sentences:
            total_lp += self.logprob(sent)
            n_tokens += len(sent) + 1
        return math.exp(-total_lp / max(n_tokens, 1))

    # ---------- генерация ----------
    def build_seed_index(self, max_words=40000, per_word=20):
        """word -> список биграммных контекстов, где встречается слово (для тематической генерации)."""
        freq_words = {w for w, _ in self.uni.most_common(max_words) if w not in (BOS, EOS)}
        index = defaultdict(list)
        for (w1, w2) in self.tri:
            for w in (w1, w2):
                if w in freq_words and len(index[w]) < per_word:
                    index[w].append((w1, w2))
        self._seed_index = dict(index)
        return self._seed_index

    def _sample(self, counter, rng):
        items = list(counter.items())
        weights = [c for _, c in items]
        return rng.choices([w for w, _ in items], weights=weights, k=1)[0]

    def generate(self, seeds=None, max_len=20, rng=None, temperature=1.0):
        """Порождение новой реплики. seeds — слова, задающие тему."""
        rng = rng or random
        if seeds and self._seed_index is None:
            self.build_seed_index()
        ctx = None
        if seeds and self._seed_index:
            candidates = [c for s in seeds for c in self._seed_index.get(s, [])]
            if candidates:
                ctx = rng.choice(candidates)
        if ctx is None:
            keys = list(self.tri.keys())
            if not keys:
                return []
            ctx = rng.choice(keys)

        out = [ctx[0], ctx[1]]
        for _ in range(max_len):
            counter = self.tri.get(ctx)
            if not counter:
                counter = self.bi.get((ctx[1],))
            if not counter:
                counter = {w: c for w, c in self.uni.most_common(200) if w not in (BOS,)}
            if not counter:
                break
            if temperature <= 0:
                w = max(counter.items(), key=lambda kv: kv[1])[0]
            else:
                w = self._sample(counter, rng)
            if w == EOS:
                break
            if w == BOS:
                continue
            out.append(w)
            ctx = (ctx[1], w)
        while out and out[0] in (BOS, EOS):
            out.pop(0)
        return self._trim(out)

    @staticmethod
    def _trim(tokens):
        """Оставляет первое законченное предложение и убирает мусор по краям."""
        cut = len(tokens)
        for i, tok in enumerate(tokens):
            if tok in (".", "?", "!") and i >= 2:
                cut = i + 1
                break
        out = []
        for tok in tokens[:cut]:
            if not out and not tok[0].isalnum():      # не начинать со знака
                continue
            if out and tok == out[-1] and tok in (".", "?", "!"):
                continue                              # не дублировать точки
            out.append(tok)
        return out

    # ---------- сохранение ----------
    def save(self, path):
        state = {
            "order": self.order, "D": self.D, "min_count_tri": self.min_count_tri,
            "min_count_bi": self.min_count_bi, "uni": self.uni, "bi": self.bi,
            "tri": self.tri, "bi_total": self.bi_total, "tri_total": self.tri_total,
            "total": self.total, "V": self.V,
        }
        with open(path, "wb") as f:
            pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path):
        with open(path, "rb") as f:
            state = pickle.load(f)
        lm = cls(order=state["order"], discount=state["D"],
                 min_count_tri=state["min_count_tri"], min_count_bi=state["min_count_bi"])
        for k, v in state.items():
            setattr(lm, k, v)
        return lm

    def stats(self):
        return {
            "tokens": self.total,
            "unigram_types": len(self.uni),
            "bigram_contexts": len(self.bi),
            "trigram_contexts": len(self.tri),
            "trigram_types": sum(len(v) for v in self.tri.values()) if self.tri else 0,
        }
