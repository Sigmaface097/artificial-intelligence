import marimo

__generated_with = "0.9.0"
app = marimo.App(width="medium")


@app.cell
def __():
    import marimo as mo

    return (mo,)


@app.cell
def __(mo):
    mo.md("""
# LTX-2.5 — видео со синхронизированным звуком

Пиши промпт, выбирай длительность и жми **Сгенерировать**. Модель работает локально
на карте этого ноутбука, видео остаётся у тебя.

Первый запуск в molab: веса (~66 ГиБ) придётся скачать один раз в рамках сессии —
это займёт время и место. Если ноутбук не находит код, он скачает архив репозитория сам.
""")
    return


@app.cell
def __():
    import pathlib
    import sys

    def find_repo(start):
        here = pathlib.Path(start).resolve()
        for cand in [here, *here.parents]:
            if (cand / "ltx_app" / "runner.py").is_file():
                return cand
        import tarfile
        import tempfile
        import urllib.request

        url = ("https://codeload.github.com/Sigmaface097/artificial-intelligence/"
               "tar.gz/refs/heads/arena/82a6284e-artificial-intelligence")
        tmp = pathlib.Path(tempfile.mkdtemp())
        archive = tmp / "repo.tar.gz"
        urllib.request.urlretrieve(url, archive)
        with tarfile.open(archive) as tar:
            try:
                tar.extractall(tmp, filter="data")
            except TypeError:
                tar.extractall(tmp)
        return next(tmp.glob("artificial-intelligence-*"))

    root = find_repo(pathlib.Path.cwd())
    sys.path.insert(0, str(root))
    return pathlib, root, sys


@app.cell
def __(mo, root):
    from ltx_app.config import MODEL_ROOT, check_models

    status = check_models()
    if status.ok:
        st = mo.md(f"✅ Модель на месте: **{status.total_gb:.1f} ГБ** в `{MODEL_ROOT}`")
    else:
        missing = "\n".join(f"- `{name}`" for name in status.missing)
        st = mo.md(
            f"❌ Веса не найдены в `{MODEL_ROOT}`\n\n{missing}\n\n"
            "Скачай их один раз в терминале:\n\n"
            "```bash\nbash setup.sh\n```\n\n"
            "Нужен доступ к `Lightricks/LTX-2.5` на HuggingFace (принять условия) и токен."
        )
    st
    return check_models, status, st


@app.cell
def __(mo):
    hf_token = mo.ui.text(
        label="HF-токен (нужен только для скачивания весов, начинается с hf_)",
        kind="password",
        value="",
        full_width=True,
    )
    setup_btn = mo.ui.run_button(label="Установить LTX-2.5 (~66 ГиБ)")
    mo.vstack([
        mo.md("**Шаг 1 — установка.** Разово для этой сессии: клон LTX-2, зависимости, веса.\n"
              "Занимает десятки минут и ~100 ГБ диска. Токен нужен, если модель ещё не скачана "
              "и репозиторий на HuggingFace закрыт."),
        hf_token,
        setup_btn,
    ])
    return hf_token, setup_btn


@app.cell
def __(hf_token, mo, root, setup_btn):
    install_log = ""
    install_ok = None
    if setup_btn.value:
        import os
        import subprocess

        env = dict(os.environ)
        token = (hf_token.value or "").strip()
        if token:
            env["HF_TOKEN"] = token
        proc = subprocess.run(
            ["bash", "setup.sh"],
            cwd=str(root),
            env=env,
            capture_output=True,
            text=True,
        )
        install_ok = proc.returncode == 0
        tail = (proc.stdout[-6000:] + proc.stderr[-3000:]).strip()
        install_log = tail or "(пусто)"
    if install_ok is True:
        head = mo.md("### ✅ Установка завершена — перезапусти ячейку статуса выше")
    elif install_ok is False:
        head = mo.md("### ❌ Установка упала, смотри лог")
    else:
        head = mo.md("")
    view = mo.vstack([head, mo.accordion({"Лог установки": mo.md(f"```\n{install_log}\n```")})
                      if install_log else mo.md("")])
    view
    return install_log, install_ok, view


@app.cell
def __(mo):
    prompt = mo.ui.text_area(
        label="Промпт",
        rows=6,
        value=(
            "Средний план: человек в зелёной кепке и голубой рубашке смотрит в камеру, "
            "улыбается и говорит: «Это лучший инструмент, который я видел». "
            "Слышен его голос, фон — светлая стена, камера статична."
        ),
    )
    duration = mo.ui.slider(start=1, stop=60, value=5, step=1, label="Длительность, секунд")
    resolution = mo.ui.dropdown(
        options=[
            "1024×1536 (портрет)",
            "1536×1024 (альбом)",
            "768×1280 (быстрее)",
            "1280×768 (быстрее, альбом)",
            "512×768 (черновик)",
            "2176×3840 (4K)",
        ],
        value="1024×1536 (портрет)",
        label="Разрешение",
    )
    fps = mo.ui.dropdown(options=[24, 25, 30], value=24, label="fps")
    mo.vstack([prompt, duration, mo.hstack([resolution, fps])])
    return duration, fps, prompt, resolution


@app.cell
def __(duration, fps, mo):
    from ltx_app.runner import frames_to_seconds, snap_frames

    frames = snap_frames(duration.value, fps.value)
    note = mo.md(
        f"**{frames} кадров** → {frames_to_seconds(frames, fps.value):.2f} с при {fps.value} fps "
        f"(LTX округляет длину до сетки 8k+1)."
        + ("\n\nДлинный клип: включится оконная генерация, время растёт примерно линейно."
           if frames > 121 else "")
    )
    note
    return frames, note


@app.cell
def __(mo):
    seed = mo.ui.number(value=42, label="seed")
    quantization = mo.ui.dropdown(["none", "fp8-cast"], value="none", label="Квантизация")
    offload = mo.ui.dropdown(["none", "cpu", "disk"], value="none", label="Offload")
    chunk = mo.ui.checkbox(value=True, label="Оконная генерация длинных клипов")
    run = mo.ui.run_button(label="Сгенерировать")
    mo.hstack([seed, quantization, offload, chunk, run], justify="start", wrap=True)
    return chunk, offload, quantization, run, seed


@app.cell
def __(chunk, duration, fps, offload, prompt, quantization, resolution, run, seed):
    error = None
    result = None
    lines = []

    if run.value:
        from ltx_app.config import RESOLUTIONS
        from ltx_app.runner import GenRequest, generate

        width, height = RESOLUTIONS[resolution.value]
        req = GenRequest(
            prompt=prompt.value,
            duration_s=duration.value,
            fps=int(fps.value),
            width=width,
            height=height,
            seed=int(seed.value),
            quantization=quantization.value,
            offload=offload.value,
            long_video=chunk.value,
        )
        try:
            result = generate(req, on_log=lines.append)
        except Exception as exc:  # noqa: BLE001
            error = f"{type(exc).__name__}: {exc}"
    return error, lines, req, result


@app.cell
def __(error, lines, mo, result):
    if error:
        out = mo.md(f"### ❌ Ошибка\n\n```\n{error}\n```")
    elif result:
        from ltx_app.media import video_component

        out = mo.vstack([
            mo.md(f"✅ {result.frames} кадров ≈ {result.seconds:.2f} с, "
                  f"генерация заняла {result.elapsed:.0f} с\n\nфайл: `{result.path}`"),
            video_component(result.path, mo),
        ])
    else:
        out = mo.md("Здесь появится видео.")
    out
    return (out,)


@app.cell
def __(lines, mo):
    log = mo.accordion({
        "Лог пайплайна": mo.md("```\n" + "\n".join(lines[-80:]) + "\n```") if lines else mo.md("пусто")
    })
    log
    return (log,)


@app.cell
def __(mo):
    mo.md("""
### Если что-то не так

| Симптом | Что делать |
|---|---|
| `Веса не найдены` | `bash setup.sh` в терминале, нужен токен HuggingFace |
| `CUDA out of memory` | квантизация `fp8-cast` и offload `cpu` |
| Очень медленно | уменьшить разрешение до 768×1280, оставить 5 секунд |
| Не хватает места | веса занимают ~66 ГБ, ещё столько же лучше иметь свободными |
""")
    return


if __name__ == "__main__":
    app.run()
