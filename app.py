"""Точка входа веб-интерфейса.

    python app.py                 # http://127.0.0.1:7860
    PORT=8080 python app.py       # другой порт
"""
from __future__ import annotations

import os

import gradio as gr

from ltx_app.ui import CSS, build_ui


def main() -> None:
    port = int(os.environ.get("PORT", "7860"))
    host = os.environ.get("HOST", "0.0.0.0")
    demo = build_ui()
    demo.queue()
    demo.launch(
        server_name=host, server_port=port, show_error=True,
        theme=gr.themes.Soft(), css=CSS,
    )


if __name__ == "__main__":
    main()
