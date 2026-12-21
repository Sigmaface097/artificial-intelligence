"""Показ локального mp4 в marimo: сначала штатный компонент, потом запасной через base64."""
from __future__ import annotations

import base64
from pathlib import Path


def video_component(path: str | Path, mo) -> object:
    """Возвращает элемент marimo с видеофайлом."""
    path = Path(path)
    if not path.is_file():
        return mo.md(f"файл не найден: `{path}`")

    # В новых версиях marimo умеет отдавать локальные файлы сам
    try:
        return mo.video(src=str(path), controls=True)
    except Exception:  # noqa: BLE001
        pass

    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return mo.Html(
        f'<video controls autoplay loop style="max-width:100%;border-radius:8px" '
        f'src="data:video/mp4;base64,{data}"></video>'
    )


def audio_component(path: str | Path, mo) -> object:
    path = Path(path)
    if not path.is_file():
        return mo.md(f"файл не найден: `{path}`")
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return mo.Html(
        f'<audio controls style="width:100%" src="data:audio/wav;base64,{data}"></audio>'
    )
