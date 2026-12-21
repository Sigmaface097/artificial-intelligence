"""Обучение всех компонентов на реальных корпусах.

Полное обучение:
    PYTHONPATH=src python3 -m chatbot.train \
        --dailydialog-dir "data/raw/xdailydialog-ru-main/data/input" \
        --cornell-dir "data/raw/Seq2Seq-Chatbot-master/Datasets/cornell movie-dialogs corpus" \
        --out models

Только ранжировщик (остальное уже обучено):
    PYTHONPATH=src python3 -m chatbot.train ... --stages ranker
"""
import argparse
import os
import random
import time

from .actnb import ActClassifier
from .corpus import iter_pairs, iter_utterances, load_cornell, load_daily_dialog
from .lm import NGramLM
from .ranker import FEATURES, Ranker, featurize
from .responder import BM25Index
from .tokenizer import detokenize, tokenize, words


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dailydialog-dir", default=None)
    ap.add_argument("--cornell-dir", default=None)
    ap.add_argument("--extra-pairs", default=None, help="свой корпус: реплика<TAB>ответ")
    ap.add_argument("--out", default="models")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--stages", default="lm,index,act,ranker")
    ap.add_argument("--max-ranker-pairs", type=int, default=4000)
    args = ap.parse_args()
    stages = {s.strip() for s in args.stages.split(",") if s.strip()}
    random.seed(args.seed)
    rng = random.Random(args.seed)
    os.makedirs(args.out, exist_ok=True)

    dd_train, dd_dev = [], []
    if args.dailydialog_dir and (stages & {"lm", "index", "act", "ranker"}):
        t0 = time.time()
        dd_train = load_daily_dialog(os.path.join(args.dailydialog_dir, "train.jsonl"))
        dd_dev = load_daily_dialog(os.path.join(args.dailydialog_dir, "dev.jsonl"))
        log(f"DailyDialog: {len(dd_train)} диалогов train, {len(dd_dev)} dev ({time.time()-t0:.1f}s)")

    cornell = []
    if args.cornell_dir:
        t0 = time.time()
        cornell = load_cornell(args.cornell_dir)
        log(f"Cornell: {len(cornell)} диалогов ({time.time()-t0:.1f}s)")

    extra = []
    if args.extra_pairs:
        from .corpus import load_pairs
        extra = load_pairs(args.extra_pairs)
        log(f"Свой корпус: {len(extra)} пар")

    train_dialogs = dd_train + cornell + extra

    # 1. Языковая модель
    if "lm" in stages:
        t0 = time.time()
        lm = NGramLM(order=3, min_count_tri=2, min_count_bi=1)
        lm.train(tokenize(u) for u in iter_utterances(train_dialogs))
        log(f"LM обучена за {time.time()-t0:.1f}s: {lm.stats()}")
        lm.save(os.path.join(args.out, "lm.pkl"))
    else:
        lm = NGramLM.load(os.path.join(args.out, "lm.pkl"))

    # 2. Индекс ответов
    if "index" in stages:
        t0 = time.time()
        index = BM25Index()
        index.build(iter_pairs(train_dialogs))
        log(f"BM25-индекс за {time.time()-t0:.1f}s: {index.stats()}")
        index.save(os.path.join(args.out, "index.pkl"))
    else:
        index = BM25Index.load(os.path.join(args.out, "index.pkl"))

    # 3. Классификатор речевого акта
    if "act" in stages:
        t0 = time.time()
        act = ActClassifier()
        act.train([(t["text"], t["act"]) for d in dd_train for t in d if t["act"]])
        act.save(os.path.join(args.out, "actnb.json"))
        log(f"NB-классификатор акта: {len(act.vocab)} слов, {len(act.classes)} класса ({time.time()-t0:.1f}s)")

    # 4. Ранжировщик
    if "ranker" in stages:
        t0 = time.time()
        dev_pairs = list(iter_pairs(dd_dev))[: args.max_ranker_pairs]
        lm.build_seed_index()
        labels = []
        for ctx, gold in dev_pairs:
            negs = []
            for _ in range(10):                                    # чужие реплики из корпуса
                cand = index.docs[rng.randrange(len(index.docs))]
                if cand.strip().lower() != gold.strip().lower():
                    negs.append(cand)
            for _ in range(5):                                     # порождённые моделью
                toks = lm.generate(max_len=16, rng=rng)
                if len(toks) >= 2:
                    negs.append(detokenize(toks))
            negs.append(ctx)                                       # эхо собственной реплики
            qw = set(words(ctx))
            for _, doc_id in index.search(ctx, k=3):                # явные пересказы запроса
                cand = index.docs[doc_id]
                cw = set(words(cand))
                if cw and len(cw & qw) / len(cw) >= 0.6:
                    negs.append(cand)
            if negs:
                labels.append((ctx, gold, negs))

        # нормировка по всем кандидатам, затем обучение
        def feats(ctx, cand):
            return featurize(ctx, cand, lm, index.score_text(ctx, cand), index=index)

        examples = [(feats(ctx, gold), [feats(ctx, n) for n in negs]) for ctx, gold, negs in labels]
        ranker = Ranker().train(examples, epochs=12, lr=0.05)
        ranker.save(os.path.join(args.out, "ranker.json"))
        log(f"Ранжировщик обучен на {len(examples)} примерах ({time.time()-t0:.1f}s)")
        log("веса: " + ", ".join(f"{n}={w:+.3f}" for n, w in zip(FEATURES, ranker.w)))

    total_pairs = sum(1 for _ in iter_pairs(train_dialogs))
    log(f"Готово. Пар «контекст→ответ» в обучении: {total_pairs}")


if __name__ == "__main__":
    main()
