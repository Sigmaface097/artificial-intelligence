"""Диалоговый движок: состояние диалога, политика, выбор и проверка ответа."""
import os
import random

from .actnb import ACT_NAMES, ActClassifier
from .lm import NGramLM
from .ranker import Ranker, featurize
from .responder import BM25Index
from .tokenizer import detokenize, words

FALLBACKS = [
    "Could you say that differently? I did not catch the subject.",
    "Tell me a bit more — what exactly do you mean?",
    "I have nothing on that topic yet. Ask me another way.",
]

GREETING_WORDS = {"hi", "hello", "hey", "привет", "здравствуй", "здорово", "хай"}
FAREWELL_WORDS = {"bye", "goodbye", "пока", "свидания", "прощай"}
THANKS_WORDS = {"thanks", "thank", "спасибо", "благодарю"}

GREETING_REPLIES = ["Hi! Nice to see you.", "Hello! How can I help you?", "Hi there! What is on your mind?"]
FAREWELL_REPLIES = ["Goodbye! Come back any time.", "See you later!", "Bye! It was nice talking to you."]
THANKS_REPLIES = ["You are welcome.", "My pleasure.", "Any time."]

GENERATION_GATE = 2.0   # ниже этой релевантности поиск считается слабым


class Chat:
    def __init__(self, model_dir, n_retrieve=30, n_generate=12, seed=None, creative=True):
        self.lm = NGramLM.load(os.path.join(model_dir, "lm.pkl"))
        self.index = BM25Index.load(os.path.join(model_dir, "index.pkl"))
        self.ranker = Ranker.load(os.path.join(model_dir, "ranker.json"))
        self.act = ActClassifier.load(os.path.join(model_dir, "actnb.json"))
        self.history = []
        self.n_retrieve = n_retrieve
        self.n_generate = n_generate
        self.creative = creative
        self.rng = random.Random(seed)
        self.lm.build_seed_index()

    # ---------- вспомогательное ----------
    @staticmethod
    def _containment(a, b):
        """Какая доля слов b взята из a (ловим пересказ реплики пользователя)."""
        sa, sb = set(words(a)), set(words(b))
        return len(sa & sb) / len(sb) if sb else 0.0

    @staticmethod
    def _jaccard(a, b):
        sa, sb = set(words(a)), set(words(b))
        if not sa or not sb:
            return 0.0
        return len(sa & sb) / len(sa | sb)

    def _intent(self, text):
        toks = words(text)
        if not toks:
            return None
        short = len(toks) <= 4
        if short and set(toks) & GREETING_WORDS:
            return "greeting"
        if short and set(toks) & FAREWELL_WORDS:
            return "farewell"
        if short and set(toks) & THANKS_WORDS:
            return "thanks"
        return None

    def _seeds(self, text, k=3):
        toks = [w for w in words(text) if w in self.index.idf and w not in self.index.stopwords]
        if not toks:
            return []
        return sorted(set(toks), key=lambda w: -self.index.idf[w])[:k]

    def _candidates(self, text):
        cands, seen = [], set()
        retrieved = self.index.search(text, k=self.n_retrieve)
        for score, doc_id in retrieved:
            resp = self.index.docs[doc_id]
            key = " ".join(words(resp))
            if key in seen:
                continue
            seen.add(key)
            cands.append((resp, score, "retrieval"))

        best_bm25 = retrieved[0][0] if retrieved else 0.0
        if self.creative and best_bm25 < GENERATION_GATE:
            seeds = self._seeds(text)
            for _ in range(self.n_generate):
                toks = self.lm.generate(seeds=seeds or None, max_len=18, rng=self.rng)
                if len(toks) < 3:
                    continue
                resp = detokenize(toks)
                key = " ".join(words(resp))
                if key in seen:
                    continue
                seen.add(key)
                cands.append((resp, self.index.score_text(text, resp), "generated"))

        # не пересказывать реплику пользователя (короткие ответы вроде «да» не трогаем)
        return [c for c in cands
                if not (len(words(c[0])) >= 4 and self._containment(text, c[0]) >= 0.8)]

    # ---------- основной метод ----------
    def respond(self, user_text, debug=False):
        act = self.act.predict(user_text)
        intent = self._intent(user_text)

        if intent in ("greeting", "farewell", "thanks"):
            pool = {"greeting": GREETING_REPLIES, "farewell": FAREWELL_REPLIES,
                    "thanks": THANKS_REPLIES}[intent]
            result = {"text": self.rng.choice(pool), "act": ACT_NAMES.get(act, "inform"),
                      "source": f"rule:{intent}", "confidence": 1.0, "alternatives": []}
            self.history.append({"user": user_text, "bot": result["text"]})
            return result

        raw = self._candidates(user_text)
        scored = []
        for text, bm25, source in raw:
            feats = featurize(user_text, text, self.lm, bm25_score=bm25, index=self.index)
            score = self.ranker.score(feats)
            if self.history and self.history[-1]["bot"] == text:
                score -= 5.0                      # не повторять предыдущую реплику
            scored.append((score, text, feats, source))
        scored.sort(key=lambda x: -x[0])

        if not scored:
            result = {"text": self.rng.choice(FALLBACKS), "act": ACT_NAMES.get(act, "inform"),
                      "source": "fallback", "confidence": 0.0, "alternatives": []}
        else:
            best = scored[0]
            margin = best[0] - (scored[1][0] if len(scored) > 1 else 0.0)
            result = {
                "text": best[1],
                "act": ACT_NAMES.get(act, "inform"),
                "source": best[3],
                "confidence": round(1.0 / (1.0 + pow(2.718, -4.0 * margin)), 3),
                "score": round(best[0], 3),
                "alternatives": [{"text": s[1], "score": round(s[0], 3), "source": s[3]}
                                 for s in scored[1:4]],
            }
            if debug:
                result["features"] = self.ranker.explain(best[2])
                result["candidates"] = len(raw)
        self.history.append({"user": user_text, "bot": result["text"]})
        return result

    def reset(self):
        self.history = []
