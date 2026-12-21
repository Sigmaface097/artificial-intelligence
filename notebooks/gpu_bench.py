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
# Замер GPU: сколько на самом деле даёт карта

Этот ноутбук измеряет **реальную** производительность того устройства, на котором
он запущен: TFLOPS на матричном умножении в FP32, BF16 и FP16, пропускную способность
памяти и прогноз времени обучения по замеру, а не по паспорту.

Если GPU не подключён — нажми кнопку ресурсов в шапке ноутбука и выбери карту.
Расчёт занимает несколько секунд.
""")
    return


@app.cell
def __():
    import pathlib
    import subprocess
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

    try:
        smi = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,power.limit",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=20,
        ).stdout.strip()
    except Exception as exc:  # noqa: BLE001
        smi = f"nvidia-smi недоступен: {exc}"

    smi
    return pathlib, root, smi, subprocess, sys


@app.cell
def __(root):
    from benchmarks.gpu_bench import main as bench_main

    return (bench_main,)


@app.cell
def __(bench_main, root):
    results = bench_main(["--device", "auto", "--out", str(root / "benchmarks/results/gpu.json")])
    results
    return (results,)


@app.cell
def __(mo, results):
    info = results["info"]
    rows = [
        ("устройство", info.get("gpu_name") or f"CPU ({info.get('threads', '?')} потоков)"),
        ("FP32, TFLOP/s", results.get("fp32_tflops")),
        ("BF16, TFLOP/s", results.get("bf16_tflops", "—")),
        ("FP16, TFLOP/s", results.get("fp16_tflops", "—")),
        ("память, ГБ/с", results.get("memory_gbps")),
        ("VRAM, ГБ", info.get("vram_gb", "—")),
        ("прогноз: 10 млн параметров × 1 млрд токенов, ч",
         results.get("1e7_params_1e9_tokens_hours", "—")),
    ]
    mo.md("## Результат\n\n" + "\n".join(f"- **{k}**: {v}" for k, v in rows))
    return


@app.cell
def __(mo):
    mo.md("""
### Как читать цифры

Паспортные TFLOPS — это пик на идеальном размере матрицы. Реальный замер обычно
даёт 60–85 % от пика для FP32 и 40–70 % для BF16/FP16 на больших GEMM.

Для обучения модели полезная формула: `6 × параметры × токены` FLOP. Подставь
замеренный BF16 и утилизацию 35 % — получишь честный прогноз времени.
""")
    return


if __name__ == "__main__":
    app.run()
