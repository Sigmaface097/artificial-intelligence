"""Мини-трансформер с нуля: обучение на CPU или GPU и сравнение с триграммной языковой моделью.

Запуск:
    python -m benchmarks.mini_transformer --steps 300           # на GPU
    python -m benchmarks.mini_transformer --tiny                # дымовой прогон на CPU

Скрипт сам скачивает корпуса, если их нет в data/raw.
"""
import argparse
import json
import math
import os
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

BOS, EOS, UNK, PAD = "<s>", "</s>", "<unk>", "<pad>"

CORPORA = [
    ("https://codeload.github.com/WSHAPER/xdailydialog-ru/tar.gz/refs/heads/main", "dailydialog.tar.gz"),
    ("https://codeload.github.com/karma9874/Seq2Seq-Chatbot/tar.gz/refs/heads/master", "cornell.tar.gz"),
]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def repo_root():
    here = Path(__file__).resolve()
    for cand in here.parents:
        if (cand / "src" / "chatbot").is_dir():
            return cand
    return Path.cwd()


def extract(tar, dest):
    """Распаковка с безопасным фильтром (совместимо с Python 3.9–3.14)."""
    try:
        tar.extractall(dest, filter="data")
    except TypeError:
        tar.extractall(dest)


def ensure_corpora(root):
    """Скачивает и распаковывает корпуса, если их нет."""
    raw = root / "data" / "raw"
    daily = raw / "xdailydialog-ru-main" / "data" / "input" / "train.jsonl"
    cornell = raw / "Seq2Seq-Chatbot-master" / "Datasets"
    if daily.exists() and cornell.exists():
        return
    raw.mkdir(parents=True, exist_ok=True)
    for url, name in CORPORA:
        target = raw / name
        if not target.exists():
            log(f"скачивание {name} ...")
            urllib.request.urlretrieve(url, target)
        log(f"распаковка {name} ...")
        with tarfile.open(target) as tar:
            extract(tar, raw)


def load_sentences(root, limit=None):
    sys.path.insert(0, str(root / "src"))
    from chatbot.corpus import iter_utterances, load_cornell, load_daily_dialog

    dialogs = []
    daily = root / "data" / "raw" / "xdailydialog-ru-main" / "data" / "input" / "train.jsonl"
    if daily.exists():
        dialogs += load_daily_dialog(str(daily))
    cornell = root / "data" / "raw" / "Seq2Seq-Chatbot-master" / "Datasets" / "cornell movie-dialogs corpus"
    if cornell.exists():
        dialogs += load_cornell(str(cornell))
    if not dialogs:
        raise SystemExit("Корпуса не найдены. Запусти scripts/download_corpora.sh")
    sentences = [s for s in iter_utterances(dialogs) if s.strip()]
    if limit:
        sentences = sentences[:limit]
    log(f"реплик в корпусе: {len(sentences)}")
    return sentences


def build_vocab(sentences, max_vocab=20000):
    from collections import Counter

    counter = Counter()
    for s in sentences:
        counter.update(s.split())
    words = [w for w, c in counter.most_common(max_vocab) if c >= 2]
    itos = [BOS, EOS, UNK, PAD] + words
    return {w: i for i, w in enumerate(itos)}, itos


def encode(sentences, vocab):
    ids = []
    for s in sentences:
        ids.append(vocab[BOS])
        ids.extend(vocab.get(w, vocab[UNK]) for w in s.split())
        ids.append(vocab[EOS])
    return ids


class TinyLM(nn.Module):
    def __init__(self, vocab_size, d_model=256, nhead=8, layers=4, ff=1024,
                 max_len=128, dropout=0.1):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=ff,
            dropout=dropout, batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers)
        self.head = nn.Linear(d_model, vocab_size)
        self.max_len = max_len

    def forward(self, x):
        n = x.size(1)
        h = self.emb(x) + self.pos(torch.arange(n, device=x.device))
        mask = torch.triu(torch.ones(n, n, device=x.device, dtype=torch.bool), diagonal=1)
        h = self.encoder(h, mask=mask)
        return self.head(h)


def make_windows(token_ids, seq_len, device):
    n = (len(token_ids) - 1) // seq_len
    data = torch.tensor(token_ids[: n * seq_len + 1], dtype=torch.long)
    return data.unfold(0, seq_len + 1, seq_len).to(device)


def batch_loss(model, batch):
    logits = model(batch[:, :-1])
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), batch[:, 1:].reshape(-1))


def train(model, windows, steps, batch_size, lr, device, log_every=50):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    model.train()
    n = windows.size(0)
    t0 = time.perf_counter()
    tokens_seen = 0
    losses = []
    for step in range(1, steps + 1):
        idx = torch.randint(0, n, (batch_size,), device=device)
        batch = windows[idx]
        loss = batch_loss(model, batch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        tokens_seen += batch_size * (batch.size(1) - 1)
        losses.append(loss.item())
        if step % log_every == 0 or step == 1:
            dt = time.perf_counter() - t0
            log(f"шаг {step}/{steps}  loss {sum(losses[-log_every:]) / len(losses[-log_every:]):.3f}  "
                f"{tokens_seen / dt:,.0f} ток/с")
    return {"steps": steps, "seconds": round(time.perf_counter() - t0, 1),
            "tokens": tokens_seen, "final_loss": round(sum(losses[-20:]) / min(20, len(losses)), 3)}


@torch.no_grad()
def perplexity(model, sentences, vocab, device, max_sentences=1500):
    model.eval()
    total_nll, total_tokens = 0.0, 0
    for s in sentences[:max_sentences]:
        ids = [vocab[BOS]] + [vocab.get(w, vocab[UNK]) for w in s.split()] + [vocab[EOS]]
        if len(ids) < 3 or len(ids) > model.max_len:
            continue
        x = torch.tensor([ids], dtype=torch.long, device=device)
        logits = model(x[:, :-1])
        nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1),
                              reduction="sum")
        total_nll += nll.item()
        total_tokens += x.size(1) - 1
    return math.exp(total_nll / max(total_tokens, 1)), total_tokens


def trigram_perplexity(root, sentences, max_sentences=1500):
    """Перплексия нашей триграммной модели на тех же предложениях (если модели обучены)."""
    lm_path = root / "models" / "lm.pkl"
    if not lm_path.exists():
        return None, 0
    sys.path.insert(0, str(root / "src"))
    from chatbot.lm import NGramLM
    from chatbot.tokenizer import words

    lm = NGramLM.load(str(lm_path))
    total_lp, total_tokens = 0.0, 0
    for s in sentences[:max_sentences]:
        toks = words(s)
        if not toks:
            continue
        total_lp += lm.logprob(toks)
        total_tokens += len(toks) + 1
    return math.exp(-total_lp / max(total_tokens, 1)), total_tokens


@torch.no_grad()
def generate(model, vocab, itos, device, prompt="<s>", length=20, temperature=0.9):
    model.eval()
    ids = [vocab.get(w, vocab[UNK]) for w in prompt.split()]
    x = torch.tensor([ids], dtype=torch.long, device=device)
    out = list(ids)
    for _ in range(length):
        logits = model(x[:, -model.max_len:])[:, -1, :] / temperature
        probs = F.softmax(logits, dim=-1)
        nxt = torch.multinomial(probs, 1).item()
        out.append(nxt)
        x = torch.cat([x, torch.tensor([[nxt]], device=device)], dim=1)
        if nxt == vocab[EOS]:
            break
    return " ".join(itos[i] for i in out[1:] if itos[i] not in (BOS, PAD))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seq-len", type=int, default=64)
    ap.add_argument("--vocab", type=int, default=20000)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--sentences", type=int, default=None)
    ap.add_argument("--tiny", action="store_true", help="крошечная модель для проверки на CPU")
    ap.add_argument("--out", default="benchmarks/results/mini_transformer.json")
    args = ap.parse_args(argv)

    if args.tiny:
        args.steps, args.batch, args.seq_len = 20, 8, 32
        args.d_model, args.layers, args.heads, args.vocab = 64, 2, 2, 2000
        args.sentences = args.sentences or 20000

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    if device.type == "cuda":
        name = torch.cuda.get_device_properties(0).name
        vram = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
        log(f"устройство: {name}, {vram:.1f} ГБ VRAM")
    else:
        log(f"устройство: CPU, потоков {torch.get_num_threads()}")

    root = repo_root()
    ensure_corpora(root)
    sentences = load_sentences(root, args.sentences)

    split = int(len(sentences) * 0.97)
    train_sent, test_sent = sentences[:split], sentences[split:]
    vocab, itos = build_vocab(train_sent, args.vocab)
    log(f"словарь: {len(itos)} токенов")

    token_ids = encode(train_sent, vocab)
    windows = make_windows(token_ids, args.seq_len, device)
    log(f"окон по {args.seq_len} токенов: {windows.size(0):,}")

    model = TinyLM(len(itos), d_model=args.d_model, nhead=args.heads,
                   layers=args.layers, ff=args.d_model * 4, max_len=args.seq_len + 2).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    log(f"параметров в модели: {n_params:,}")

    result = {
        "device": str(device),
        "gpu": torch.cuda.get_device_properties(0).name if device.type == "cuda" else None,
        "params": n_params,
        "vocab": len(itos),
        "seq_len": args.seq_len,
        "batch": args.batch,
        "lr": args.lr,
    }
    result.update(train(model, windows, args.steps, args.batch, args.lr, device))

    ppl, n_tokens = perplexity(model, test_sent, vocab, device)
    result["transformer_perplexity"] = round(ppl, 1)
    result["transformer_ppl_tokens"] = n_tokens
    log(f"перплексия трансформера на отложенных репликах: {ppl:.1f} ({n_tokens:,} токенов)")

    tri_ppl, tri_tokens = trigram_perplexity(root, test_sent)
    if tri_ppl:
        result["trigram_perplexity"] = round(tri_ppl, 1)
        result["trigram_ppl_tokens"] = tri_tokens
        log(f"перплексия триграммной LM на тех же репликах: {tri_ppl:.1f}")

    print("\nпорождение (temperature 0.9):")
    for _ in range(5):
        result.setdefault("samples", []).append(generate(model, vocab, itos, device))
        print("  ", result["samples"][-1])

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    log(f"результаты сохранены в {out}")
    return result


if __name__ == "__main__":
    main()
