"""Быстрые проверки корректности компонентов (без обученных моделей)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from chatbot.corpus import iter_pairs, load_pairs  # noqa: E402
from chatbot.lm import NGramLM  # noqa: E402
from chatbot.ranker import Ranker, featurize  # noqa: E402
from chatbot.responder import BM25Index  # noqa: E402
from chatbot.tokenizer import detokenize, tokenize  # noqa: E402

DATA = [
    "i would like a cup of coffee .",
    "here you are , sir .",
    "thank you .",
    "do you want anything else ?",
    "no , that is all .",
]


def test_tokenizer():
    assert tokenize("Hello, world!") == ["hello", ",", "world", "!"]
    assert detokenize(["hello", ",", "world", "!"]) == "Hello, world!"


def test_lm_generates_and_scores():
    lm = NGramLM(min_count_tri=1)
    lm.train([tokenize(s) for s in DATA])
    lp = lm.logprob(tokenize("i would like a cup of coffee ."))
    assert lp < 0
    toks = lm.generate(max_len=8)
    assert isinstance(toks, list) and all(isinstance(t, str) for t in toks)


def test_index_finds_document():
    idx = BM25Index()
    idx.build([("coffee", "here you are , sir ."), ("money", "no , that is all .")])
    hits = idx.search("here you are", k=1)
    assert hits and idx.docs[hits[0][1]].startswith("here")


def test_ranker_prefers_relevant():
    lm = NGramLM(min_count_tri=1)
    lm.train([tokenize(s) for s in DATA])
    idx = BM25Index()
    idx.build([("a", s) for s in DATA])
    r = Ranker()
    r.w = [0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    good = featurize("i want coffee", "i would like a cup of coffee .", lm, 5.0, idx)
    bad = featurize("i want coffee", "no , that is all .", lm, 0.0, idx)
    assert r.score(good) > r.score(bad)


def test_pairs_loader(tmpdir="/tmp"):
    path = os.path.join(tmpdir, "pairs_test.tsv")
    with open(path, "w", encoding="utf-8") as f:
        f.write("привет\nздравствуй\n")
        f.write("как дела ?\tхорошо , а у тебя ?\n")
    dialogs = load_pairs(path)
    assert len(dialogs) == 1 and len(list(iter_pairs(dialogs))) == 1


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
