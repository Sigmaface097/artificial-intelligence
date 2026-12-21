"""Загрузчики корпусов диалогов.

Поддерживаемые форматы:
  * dailydialog  — jsonl с полями id/dialog_id/turn_idx/text/act/emotion
  * cornell      — movie_lines.txt + movie_conversations.txt
  * pairs        — tsv/txt: "<реплика пользователя>\t<ответ>" на строку (для своего корпуса)
  * jsonl-dialog — jsonl, {"turns": ["...", "..."]} на строку (для своего корпуса)

Любой новый корпус (в том числе русский) подключается одной функцией:
она должна вернуть список диалогов, где диалог — список строк (реплик по порядку).
"""
import json
import os

from .tokenizer import clean_text

CLEAN = clean_text


def load_daily_dialog(path):
    """Возвращает список диалогов: [{ 'turns': [ {text, act, emotion}, ... ] }]"""
    by_dialog = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            did = row.get("dialog_id")
            by_dialog.setdefault(did, []).append(row)
    dialogs = []
    for did in sorted(by_dialog):
        turns = sorted(by_dialog[did], key=lambda r: r.get("turn_idx", 0))
        dialogs.append(
            [
                {
                    "text": CLEAN(t.get("text", "")),
                    "act": int(t.get("act", 0)),
                    "emotion": int(t.get("emotion", 0)),
                }
                for t in turns
            ]
        )
    return dialogs


def load_cornell(corpus_dir, max_lines=None):
    """Возвращает список диалогов: [[{text, act, emotion}, ...], ...]"""
    lines_path = os.path.join(corpus_dir, "movie_lines.txt")
    conv_path = os.path.join(corpus_dir, "movie_conversations.txt")
    lines = {}
    with open(lines_path, encoding="utf-8", errors="ignore") as f:
        for row in f:
            parts = row.rstrip("\n").split(" +++$+++ ")
            if len(parts) < 5:
                continue
            lines[parts[0]] = CLEAN(parts[4])
            if max_lines and len(lines) >= max_lines:
                break
    dialogs = []
    with open(conv_path, encoding="utf-8", errors="ignore") as f:
        for row in f:
            parts = row.rstrip("\n").split(" +++$+++ ")
            if len(parts) < 4:
                continue
            try:
                ids = json.loads(parts[3].replace("'", '"'))
            except json.JSONDecodeError:
                continue
            turns = [{"text": lines[i], "act": 0, "emotion": 0} for i in ids if i in lines and lines[i]]
            if len(turns) >= 2:
                dialogs.append(turns)
    return dialogs


def load_pairs(path):
    """Каждая строка: реплика<TAB>ответ."""
    dialogs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if "\t" not in line:
                continue
            a, b = line.rstrip("\n").split("\t")[:2]
            a, b = CLEAN(a), CLEAN(b)
            if a and b:
                dialogs.append([{"text": a, "act": 0, "emotion": 0}, {"text": b, "act": 0, "emotion": 0}])
    return dialogs


def load_jsonl_dialog(path):
    dialogs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            turns = obj.get("turns") or obj.get("dialog")
            if not turns:
                continue
            clean = [{"text": CLEAN(t) if isinstance(t, str) else CLEAN(t.get("text", "")), "act": 0, "emotion": 0}
                     for t in turns]
            clean = [t for t in clean if t["text"]]
            if len(clean) >= 2:
                dialogs.append(clean)
    return dialogs


LOADERS = {
    "dailydialog": load_daily_dialog,
    "cornell": load_cornell,
    "pairs": load_pairs,
    "jsonl-dialog": load_jsonl_dialog,
}


def iter_pairs(dialogs):
    """Пары (контекст, ответ): контекст — предыдущая реплика, ответ — следующая."""
    for dialog in dialogs:
        for i in range(1, len(dialog)):
            yield dialog[i - 1]["text"], dialog[i]["text"]


def iter_utterances(dialogs):
    for dialog in dialogs:
        for turn in dialog:
            if turn["text"]:
                yield turn["text"]
