"""Настройки и проверка окружения для LTX-2.5.

Все пути переопределяются переменными окружения — код не привязан к конкретной машине.
"""
from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# Куда setup.sh клонирует официальный репозиторий Lightricks
LTX_REPO = Path(os.environ.get("LTX_REPO_DIR", REPO_ROOT / "LTX-2")).resolve()

# Куда складываются веса (структура папок повторяет HuggingFace-репозиторий)
MODEL_ROOT = Path(os.environ.get("LTX_MODEL_DIR", LTX_REPO / "models" / "ltx-2.5")).resolve()

OUTPUT_DIR = Path(os.environ.get("LTX_OUTPUT_DIR", REPO_ROOT / "outputs")).resolve()

# Компоненты модели: ключ -> путь внутри MODEL_ROOT
MODEL_FILES = {
    "transformer": "diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors",
    "text_encoder": "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors",
    "video_vae": "vae/ltx-2.5-video-vae-bf16.safetensors",
    "audio_vae": "vae/ltx-2.5-audio-vae-bf16.safetensors",
    "spatial_upsampler": "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
}

# Имена CLI-флагов для каждого компонента
MODEL_FLAGS = {
    "transformer": "--transformer-path",
    "text_encoder": "--text-encoder-path",
    "video_vae": "--video-vae-path",
    "audio_vae": "--audio-vae-path",
    "spatial_upsampler": "--spatial-upsampler-path",
}

PIPELINE_MODULE = "ltx_pipelines.distilled"

# Пресеты разрешения (ширина, высота). Обе стороны кратны 64.
RESOLUTIONS = {
    "1024×1536 (портрет, по умолчанию)": (1024, 1536),
    "1536×1024 (альбом)": (1536, 1024),
    "768×1280 (быстрее)": (768, 1280),
    "1280×768 (быстрее, альбом)": (1280, 768),
    "512×768 (черновик)": (512, 768),
    "2176×3840 (4K, нужен offload)": (2176, 3840),
}


@dataclass
class ModelStatus:
    ok: bool
    items: list[tuple[str, Path, bool, float]]   # имя, путь, найден, размер в ГБ
    total_gb: float
    missing: list[str]


def check_models() -> ModelStatus:
    items = []
    missing = []
    total = 0.0
    for key, rel in MODEL_FILES.items():
        path = MODEL_ROOT / rel
        exists = path.is_file()
        size_gb = path.stat().st_size / 1024 ** 3 if exists else 0.0
        total += size_gb
        items.append((key, path, exists, size_gb))
        if not exists:
            missing.append(rel)
    return ModelStatus(ok=not missing, items=items, total_gb=total, missing=missing)


def find_python() -> str:
    """Интерпретатор, в котором установлен пакет ltx_pipelines."""
    override = os.environ.get("LTX_PYTHON")
    if override:
        return override
    # если запущены из окружения LTX-2 (uv sync / pip install -e), подойдёт текущий
    return shutil.which("python") or "python3"


def pipeline_available(python: str | None = None) -> tuple[bool, str]:
    """Установлен ли пакет ltx_pipelines."""
    import subprocess

    python = python or find_python()
    try:
        proc = subprocess.run(
            [python, "-c", "import ltx_pipelines, sys; print(getattr(ltx_pipelines, '__version__', 'ok'))"],
            capture_output=True, text=True, timeout=120,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"не удалось запустить {python}: {exc}"
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout).strip().splitlines()[-3:]
        return False, "пакет ltx_pipelines не установлен: " + " | ".join(tail)
    return True, proc.stdout.strip()


def ensure_output_dir() -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    return OUTPUT_DIR


def disk_free_gb(path: Path) -> float:
    target = path if path.exists() else path.parent
    while not target.exists() and target != target.parent:
        target = target.parent
    try:
        return shutil.disk_usage(target).free / 1024 ** 3
    except OSError:
        return 0.0
