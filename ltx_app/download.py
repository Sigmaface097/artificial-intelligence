"""Скачивание весов LTX-2.5 с HuggingFace.

Запускается из setup.sh, но можно и вручную:

    python -m ltx_app.download                      # в LTX-2/models/ltx-2.5
    python -m ltx_app.download --dry-run            # только показать список файлов
    python -m ltx_app.download --token hf_xxx       # если модель закрыта
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import MODEL_FILES, MODEL_ROOT

REPO_ID = "Lightricks/LTX-2.5"

GATED_HELP = """\
Модель на HuggingFace закрыта (gated). Что сделать:
  1. открой https://huggingface.co/Lightricks/LTX-2.5 и прими условия;
  2. создай токен с правом Read (в fine-grained включи «read gated repos»);
  3. повтори: HF_TOKEN=hf_ваш_токен bash setup.sh
"""


def download(
    dest: Path,
    repo_id: str = REPO_ID,
    token: str | None = None,
    dry_run: bool = False,
    files: list[str] | None = None,
    quiet: bool = False,
) -> int:
    """Скачивает файлы модели. Возвращает код выхода (0 — успех)."""
    names = files if files is not None else list(MODEL_FILES.values())
    dest = Path(dest).expanduser()

    if dry_run:
        for name in names:
            print(name)
        print(f"\nвсего файлов: {len(names)}, папка: {dest}")
        return 0

    try:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.utils import GatedRepoError, HfHubHTTPError
    except ImportError:
        print("нужен пакет huggingface_hub: python -m pip install huggingface_hub",
              file=sys.stderr)
        return 3

    dest.mkdir(parents=True, exist_ok=True)
    token = token or None

    for index, name in enumerate(names, 1):
        target = dest / name
        if target.is_file() and target.stat().st_size > 0:
            size_gb = target.stat().st_size / 1024 ** 3
            if not quiet:
                print(f"[{index}/{len(names)}] уже есть: {name} ({size_gb:.1f} ГБ)", flush=True)
            continue
        if not quiet:
            print(f"[{index}/{len(names)}] качаю: {name}", flush=True)
        try:
            hf_hub_download(repo_id=repo_id, filename=name, local_dir=str(dest), token=token)
        except GatedRepoError:
            print(GATED_HELP, file=sys.stderr)
            return 2
        except HfHubHTTPError as exc:
            text = str(exc)
            if "401" in text or "403" in text:
                print(GATED_HELP, file=sys.stderr)
            else:
                print(f"не удалось скачать {name}: {exc}", file=sys.stderr)
            return 2
        except Exception as exc:  # noqa: BLE001 — сеть, диск, DNS: показываем человеку
            print(f"ошибка при скачивании {name}: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 2

    if not quiet:
        print("\nвсе файлы на месте")
    return 0


def missing_files(dest: Path, names: list[str] | None = None) -> list[str]:
    names = names if names is not None else list(MODEL_FILES.values())
    dest = Path(dest).expanduser()
    return [n for n in names if not (dest / n).is_file()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Скачивание весов LTX-2.5")
    parser.add_argument("--dest", default=str(MODEL_ROOT), help="куда класть файлы")
    parser.add_argument("--repo", default=REPO_ID, help="репозиторий на HuggingFace")
    parser.add_argument("--token", default=None, help="HF-токен (иначе берётся из окружения)")
    parser.add_argument("--dry-run", action="store_true", help="только показать список файлов")
    args = parser.parse_args(argv)
    return download(Path(args.dest), repo_id=args.repo, token=args.token, dry_run=args.dry_run)


if __name__ == "__main__":
    sys.exit(main())
