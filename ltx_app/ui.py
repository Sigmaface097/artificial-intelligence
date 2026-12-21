"""Веб-интерфейс на Gradio: промпт, длительность, готовое видео.

Работает как обычный сервер: открывается в браузере по адресу из консоли.
В molab, если порты не пробрасываются наружу, используй notebook_app.py —
тот же пайплайн, но внутри ноутбука.
"""
from __future__ import annotations

import queue
import threading

import gradio as gr

from .config import RESOLUTIONS, check_models, disk_free_gb, MODEL_ROOT
from .runner import (NATIVE_WINDOW_FRAMES, GenRequest, SetupError, frames_to_seconds,
                     generate, random_seed, snap_frames)

CSS = """
.ltx-log textarea { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; }
"""


def status_markdown() -> str:
    try:
        status = check_models()
    except Exception as exc:  # noqa: BLE001
        return f"⚠️ Не удалось проверить модели: {exc}"

    lines = []
    if status.ok:
        lines.append(f"✅ Модель на месте: **{status.total_gb:.1f} ГБ** в `{MODEL_ROOT}`")
    else:
        lines.append(f"❌ Не хватает файлов модели в `{MODEL_ROOT}`")
        for name in status.missing:
            lines.append(f"- `{name}`")
        lines.append("Запусти `bash setup.sh` в терминале.")
    free = disk_free_gb(MODEL_ROOT)
    lines.append(f"Свободно на диске: **{free:.0f} ГБ**")
    if free < 20:
        lines.append("⚠️ Мало места: одна генерация 4K может занять несколько ГБ.")
    return "\n".join(lines)


def on_duration_change(seconds: float, fps: int) -> str:
    frames = snap_frames(seconds, fps)
    real = frames_to_seconds(frames, fps)
    note = (
        f"{frames} кадров → **{real:.2f} с** при {fps} fps "
        f"(LTX округляет длину до сетки 8k+1)"
    )
    if frames > NATIVE_WINDOW_FRAMES:
        note += "\n\nДлинный клип: включится оконная генерация, время растёт примерно линейно, швы сглаживаются."
    return note


def on_generate(prompt, duration, resolution, fps, seed, randomize,
                quantization, offload, long_video):
    """Генератор: отдаёт обновления лога, в конце — видеофайл."""
    if not prompt or not prompt.strip():
        yield gr.update(), gr.update(), "❌ Промпт пустой", "Введи описание сцены."
        return

    width, height = RESOLUTIONS.get(resolution, (1024, 1536))
    req = GenRequest(
        prompt=prompt.strip(),
        duration_s=float(duration),
        fps=int(fps),
        width=width,
        height=height,
        seed=random_seed() if randomize else int(seed or 0),
        quantization=quantization,
        offload=offload,
        long_video=bool(long_video),
    )
    frames = req.frames()
    header = [
        f"промпт: {req.prompt[:120]}{'...' if len(req.prompt) > 120 else ''}",
        f"длительность: {frames} кадров = {frames_to_seconds(frames, req.fps):.2f} с",
        f"разрешение: {req.width}×{req.height}, fps: {req.fps}, seed: {req.seed}",
        "-" * 60,
    ]
    log: list[str] = list(header)
    yield gr.update(), gr.update(), "⏳ Запуск пайплайна...", "\n".join(log)

    messages: queue.Queue = queue.Queue()

    def worker():
        try:
            result = generate(req, on_log=lambda m: messages.put(("log", m)))
            messages.put(("done", result))
        except SetupError as exc:
            messages.put(("error", f"Окружение не готово:\n{exc}"))
        except Exception as exc:  # noqa: BLE001
            messages.put(("error", f"{type(exc).__name__}: {exc}"))

    threading.Thread(target=worker, daemon=True).start()

    while True:
        try:
            kind, payload = messages.get(timeout=0.4)
        except queue.Empty:
            yield gr.update(), gr.update(), "⏳ Генерация идёт...", "\n".join(log[-80:])
            continue

        if kind == "log":
            log.append(str(payload))
            yield gr.update(), gr.update(), "⏳ Генерация идёт...", "\n".join(log[-80:])
        elif kind == "done":
            result = payload
            log.append("-" * 60)
            log.append(f"готово за {result.elapsed:.1f} с: {result.path}")
            info = (
                f"✅ **{result.frames} кадров ≈ {result.seconds:.2f} с**, "
                f"генерация заняла **{result.elapsed:.0f} с**\n\n"
                f"файл: `{result.path.name}`"
            )
            yield str(result.path), str(result.path), info, "\n".join(log[-80:])
            return
        else:
            log.append(str(payload))
            yield gr.update(), gr.update(), "❌ Ошибка", "\n".join(log[-80:])
            return


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="LTX-2.5 — видео со звуком") as demo:
        gr.Markdown("# LTX-2.5 — видео со звуком\n"
                    "Текст → видео со синхронизированным звуком. Модель работает локально "
                    "на твоей карте, ничего не уходит в облако.")

        with gr.Row():
            status = gr.Markdown(status_markdown())
            refresh = gr.Button("Обновить статус", size="sm", scale=0)

        with gr.Row():
            with gr.Column(scale=3):
                prompt = gr.Textbox(
                    label="Промпт",
                    lines=6,
                    placeholder=(
                        "Опиши сцену, героя, движение камеры и звук.\n"
                        "Например: крупный план человека в зелёной кепке, он говорит: "
                        "«Это лучший инструмент, который я видел», слышно шорох и глубокий голос."
                    ),
                )
                duration = gr.Slider(1, 60, value=5, step=1, label="Длительность, секунд")
                duration_note = gr.Markdown(on_duration_change(5, 24))
                with gr.Row():
                    resolution = gr.Dropdown(
                        list(RESOLUTIONS), value=list(RESOLUTIONS)[0], label="Разрешение"
                    )
                    fps = gr.Dropdown([24, 25, 30], value=24, label="Кадров в секунду")

                with gr.Accordion("Дополнительно", open=False):
                    with gr.Row():
                        seed = gr.Number(value=42, label="seed", precision=0)
                        randomize = gr.Checkbox(value=True, label="случайный seed")
                    with gr.Row():
                        quantization = gr.Dropdown(
                            ["none", "fp8-cast"], value="none",
                            label="Квантизация (fp8 экономит память)",
                        )
                        offload = gr.Dropdown(
                            ["none", "cpu", "disk"], value="none",
                            label="Offload (если не хватает VRAM)",
                        )
                    long_video = gr.Checkbox(
                        value=True, label="Оконная генерация для длинных клипов"
                    )

                button = gr.Button("Сгенерировать", variant="primary", size="lg")

            with gr.Column(scale=4):
                video = gr.Video(label="Результат", autoplay=True, height=420)
                download = gr.File(label="Скачать mp4")
                info = gr.Markdown("Готово к запуску.")

        log = gr.Textbox(label="Лог пайплайна", lines=12, max_lines=16, autoscroll=True,
                         elem_classes=["ltx-log"])

        refresh.click(status_markdown, outputs=status)
        duration.change(on_duration_change, inputs=[duration, fps], outputs=duration_note)
        fps.change(on_duration_change, inputs=[duration, fps], outputs=duration_note)
        button.click(
            on_generate,
            inputs=[prompt, duration, resolution, fps, seed, randomize,
                    quantization, offload, long_video],
            outputs=[video, download, info, log],
        )
    return demo
