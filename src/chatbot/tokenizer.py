"""Токенизация без внешних зависимостей: слова, числа, пунктуация."""
import re

TOKEN_RE = re.compile(r"[a-zа-яё]+(?:[-'][a-zа-яё]+)*|\d+|[^\sa-zа-яё\d]", re.IGNORECASE)
PUNCT = {".", "?", "!", ",", ";", ":", "…", "—", "-", "«", "»", '"', "(", ")"}
END_PUNCT = {".", "?", "!", "…"}


def tokenize(text):
    """Полная токенизация: слова + пунктуация (для языковой модели)."""
    return TOKEN_RE.findall(text.lower())


def words(text):
    """Только слова и числа (для поиска и признаков)."""
    return [t for t in tokenize(text) if t[0].isalnum()]


def clean_text(text):
    """Приводит текст корпуса в человеческий вид: пробелы перед знаками, юникод-кавычки."""
    if not text:
        return ""
    t = text.replace("\u2019", "'").replace("\u00a0", " ")
    t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(r"\s+([,.!?;:%»)\]}])", r"\1", t)
    t = re.sub(r"([«(\[{])\s+", r"\1", t)
    return t


def detokenize(tokens):
    """Склеивает токены обратно в текст."""
    out = []
    for i, tok in enumerate(tokens):
        if i == 0:
            out.append(tok)
        elif tok in PUNCT:
            out.append(tok)
        else:
            out.append(" " + tok)
    text = "".join(out)
    text = text.replace(" ?", "?").replace(" !", "!").replace(" ,", ",").replace(" .", ".")
    if text:
        text = text[0].upper() + text[1:]
    return text
