"""Оценка качества по метрикам, которые действительно что-то измеряют.

1. Перплексия языковой модели на отложенных репликах.
2. Точность классификатора речевого акта на отложенной разметке.
3. Исправность индекса: находит ли он реплику по её собственному тексту.
4. Различение: ставит ли система настоящий ответ выше ответов, подобранных для чужой реплики.
5. Примеры живых ответов и порождённых реплик.

Запуск:
    PYTHONPATH=src python3 -m chatbot.evaluate --dailydialog-dir ... --n 400
"""
import argparse
import os
import random
import time

from .actnb import ACT_NAMES, ActClassifier
from .corpus import iter_pairs, load_daily_dialog
from .dialog import Chat
from .lm import NGramLM
from .ranker import Ranker, featurize
from .responder import BM25Index
from .tokenizer import detokenize, tokenize


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="models")
    ap.add_argument("--dailydialog-dir", required=True)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    rnd = random.Random(args.seed)

    t0 = time.time()
    test = load_daily_dialog(os.path.join(args.dailydialog_dir, "test.jsonl"))
    lm = NGramLM.load(os.path.join(args.models, "lm.pkl"))
    index = BM25Index.load(os.path.join(args.models, "index.pkl"))
    ranker = Ranker.load(os.path.join(args.models, "ranker.json"))
    act = ActClassifier.load(os.path.join(args.models, "actnb.json"))
    print(f"модели загружены за {time.time()-t0:.1f}s")

    print("\n=== 1. Языковая модель")
    ppl = lm.perplexity([tokenize(t["text"]) for d in test for t in d][:1500])
    print(f"перплексия на невиданных репликах: {ppl:.1f}")
    print(f"обучена на {lm.total} токенах, {len(lm.uni)} словоформ, "
          f"{sum(len(v) for v in lm.tri.values())} триграмм")

    print("\n=== 2. Классификатор речевого акта (настоящая разметка, отложенные данные)")
    sample = [(t["text"], t["act"]) for d in test for t in d if t["act"]][:1500]
    correct = sum(1 for text, label in sample if act.predict(text) == label)
    print(f"точность: {correct/len(sample):.1%} на {len(sample)} репликах")
    print("классы:", ", ".join(ACT_NAMES[c] for c in act.classes))

    print("\n=== 3. Исправность индекса (поиск реплики по её собственному тексту)")
    docs = [rnd.randrange(len(index.docs)) for _ in range(200)]
    hits = 0
    for doc_id in docs:
        found = index.search(index.docs[doc_id], k=1)
        if found and found[0][1] == doc_id:
            hits += 1
    print(f"top-1: {hits/len(docs):.1%}")

    print("\n=== 4. Различение: настоящий ответ против ответов для чужой реплики")
    pairs = list(iter_pairs(test))[: args.n]
    right = bm25_right = 0
    for ctx, gold in pairs:
        other_ctx = pairs[rnd.randrange(len(pairs))][0]
        cands = [gold] + [index.docs[d] for _, d in index.search(other_ctx, k=5)]
        scored = []
        bm = []
        for cand in cands:
            s = index.score_text(ctx, cand)
            bm.append((s, cand))
            scored.append((ranker.score(featurize(ctx, cand, lm, s, index=index)), cand))
        if max(scored)[1] == gold:
            right += 1
        if max(bm)[1] == gold:
            bm25_right += 1
    print(f"система ставит настоящий ответ на 1-е место: {right/len(pairs):.1%}")
    print(f"BM25 без обучения:                          {bm25_right/len(pairs):.1%}")
    print("(случайное угадывание = 16.7%)")

    print("\n=== 5. Примеры ответов системы")
    chat = Chat(args.models, seed=args.seed)
    for ctx, gold in rnd.sample(pairs, min(8, len(pairs))):
        res = chat.respond(ctx)
        print(f"  человек:   {ctx}")
        print(f"  система:   {res['text']}   [{res['source']}, conf={res['confidence']}]")
        print(f"  в корпусе: {gold}")

    print("\n=== 6. Порождение новых реплик языковой моделью")
    for _ in range(5):
        print("  ", detokenize(lm.generate(max_len=14, rng=rnd)))


if __name__ == "__main__":
    main()
