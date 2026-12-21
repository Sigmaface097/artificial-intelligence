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
# Мини-трансформер с нуля против триграммной модели

Обучаем маленький трансформер (0.4–30 млн параметров) прямо в ноутбуке и сравниваем
его перплексию с триграммной языковой моделью **на одних и тех же репликах**.

Это прямой ответ на вопрос «сколько ума даёт нейросеть на этом железе за разумное
время»: одна задача, одни данные, разный подход.

Корпуса скачиваются автоматически при первом запуске (~46 МБ).
""")
    return


@app.cell
def __():
    import pathlib
    import sys

    def extract(tar, dest):
        try:
            tar.extractall(dest, filter="data")
        except TypeError:
            tar.extractall(dest)

    def find_repo(start):
        """Корень репозитория; если ноутбук открыт одиночным файлом — скачивает архив."""
        here = pathlib.Path(start).resolve()
        for cand in [here, *here.parents]:
            if (cand / "src" / "chatbot").is_dir():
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
            extract(tar, tmp)
        return next(tmp.glob("artificial-intelligence-*"))

    root = find_repo(pathlib.Path.cwd())
    sys.path.insert(0, str(root))
    return pathlib, root, sys


@app.cell
def __(mo):
    preset = mo.ui.dropdown(
        options={
            "крошечная (~0.4 млн)": "tiny",
            "маленькая (~13 млн)": "small",
            "средняя (~40 млн)": "medium",
        },
        value="маленькая (~13 млн)",
        label="размер модели",
    )
    steps = mo.ui.slider(50, 3000, value=300, step=50, label="шагов обучения")
    mo.hstack([preset, steps])
    return preset, steps


@app.cell
def __(preset):
    presets = {
        "tiny": {"d_model": 64, "layers": 2, "heads": 2, "vocab": 2000},
        "small": {"d_model": 256, "layers": 4, "heads": 8, "vocab": 20000},
        "medium": {"d_model": 384, "layers": 6, "heads": 8, "vocab": 30000},
    }
    config = presets[preset.value]
    return (config,)


@app.cell
def __(config, mo, steps):
    button = mo.ui.run_button(label="Обучить")
    mo.md(
        f"**Конфигурация:** {config['d_model']} измерений, {config['layers']} слоёв, "
        f"{config['heads']} голов, словарь {config['vocab']:,}, {steps.value} шагов."
    )
    button
    return (button,)


@app.cell
def __(button, config, root, steps):
    import torch
    from benchmarks.mini_transformer import main as train_main

    device = "cuda" if torch.cuda.is_available() else "cpu"
    args = [
        "--device", device,
        "--steps", str(steps.value),
        "--d-model", str(config["d_model"]),
        "--layers", str(config["layers"]),
        "--heads", str(config["heads"]),
        "--vocab", str(config["vocab"]),
        "--out", str(root / "benchmarks/results/mini_transformer.json"),
    ]
    result = train_main(args) if button.value else None
    result
    return (result,)


@app.cell
def __(mo, result):
    if not result:
        output = mo.md("Нажми **Обучить**, чтобы запустить обучение.")
    else:
        rows = [
            ("устройство", result["device"]),
            ("параметров", f"{result['params']:,}"),
            ("шагов", result["steps"]),
            ("время обучения, с", result["seconds"]),
            ("токенов в секунду", f"{result['tokens'] / max(result['seconds'], 1e-9):,.0f}"),
            ("перплексия трансформера", result.get("transformer_perplexity")),
            ("перплексия триграммной LM", result.get("trigram_perplexity", "модели не обучены")),
        ]
        samples = "\n".join(f"- {s}" for s in result.get("samples", []))
        output = mo.md(
            "## Результат\n\n" + "\n".join(f"- **{k}**: {v}" for k, v in rows)
            + "\n\n### Порождение\n\n" + samples
        )
    output
    return


@app.cell
def __(mo):
    mo.md("""
### Что означает сравнение

Обе модели оцениваются на отложенных репликах в **словах**, поэтому числа сопоставимы,
но не идеально: триграммная модель обучена на 5.6 млн токенов с пунктуацией и знает
весь словарь корпуса, а трансформер здесь учится на подмножестве и с урезанным словарём.

Вывод делается по разнице, а не по абсолюту: если трансформер на 13 млн параметров
обгоняет триграмму на 294 тыс. пар обучающих данных — значит для этой задачи важно
не только количество данных. Если не обгоняет — значит шагов или данных мало, и это
тоже измеряемый факт, а не мнение.
""")
    return


if __name__ == "__main__":
    app.run()
