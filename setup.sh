#!/usr/bin/env bash
# Установка LTX-2.5: клон официального репозитория, зависимости, веса (~66 ГиБ).
#
#   bash setup.sh                 # обычная установка
#   HF_TOKEN=hf_xxx bash setup.sh # если репозиторий модели закрыт (gated)
#   LTX_REPO_DIR=~/LTX-2 bash setup.sh
set -euo pipefail
cd "$(dirname "$0")"

LTX_REPO="${LTX_REPO_DIR:-$PWD/LTX-2}"
MODEL_DIR="${LTX_MODEL_DIR:-$LTX_REPO/models/ltx-2.5}"
REPO_ID="Lightricks/LTX-2.5"

PY="${LTX_PYTHON:-$(command -v python3 || command -v python)}"
echo "интерпретатор: $PY"
"$PY" - <<'PY'
import sys
assert sys.version_info >= (3, 12), (
    f"нужен Python 3.12+, а запущен {sys.version.split()[0]}. "
    "Поставь 3.12 и повтори: LTX_PYTHON=/путь/к/python3.12 bash setup.sh"
)
PY

echo
echo "== 1/4. Клонирование LTX-2 =="
if [ ! -d "$LTX_REPO/.git" ]; then
    git clone --depth 1 https://github.com/Lightricks/LTX-2.git "$LTX_REPO"
else
    echo "уже склонирован: $LTX_REPO"
fi

echo
echo "== 2/4. Зависимости =="
if command -v uv >/dev/null 2>&1; then
    echo "использую uv"
    ( cd "$LTX_REPO" && uv sync --extra natten )
    PY="$LTX_REPO/.venv/bin/python"
else
    echo "uv не найден — ставлю пакет через pip (медленнее)"
    "$PY" -m pip install -q --upgrade pip
    "$PY" -m pip install -e "$LTX_REPO/packages/ltx-pipelines"
fi
echo "интерпретатор с ltx_pipelines: $PY"

echo
echo "== 3/4. Веса модели (~66 ГиБ, это долго) =="
"$PY" -m pip install -q "huggingface_hub>=0.30"
MODEL_DIR="$MODEL_DIR" REPO_ID="$REPO_ID" HF_TOKEN="${HF_TOKEN:-}" "$PY" - <<'PY'
import os
import sys

from huggingface_hub import hf_hub_download
from huggingface_hub.utils import GatedRepoError, HfHubHTTPError

repo_id = os.environ["REPO_ID"]
model_dir = os.environ["MODEL_DIR"]
token = os.environ.get("HF_TOKEN") or None

files = [
    "diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors",
    "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors",
    "vae/ltx-2.5-video-vae-bf16.safetensors",
    "vae/ltx-2.5-audio-vae-bf16.safetensors",
    "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
]

for i, name in enumerate(files, 1):
    print(f"[{i}/{len(files)}] {name}", flush=True)
    try:
        hf_hub_download(repo_id=repo_id, filename=name, local_dir=model_dir,
                        token=token, resume_download=True)
    except GatedRepoError:
        sys.exit(
            "\nМодель закрыта (gated). Что сделать:\n"
            "  1. Открой https://huggingface.co/Lightricks/LTX-2.5 и прими условия\n"
            "  2. Создай токен с правами Read (для fine-grained включи 'read gated repos')\n"
            "  3. Повтори: HF_TOKEN=hf_ваш_токен bash setup.sh\n"
        )
    except HfHubHTTPError as exc:
        sys.exit(f"\nОшибка скачивания {name}: {exc}\nПроверь токен и сеть.")
print("\nвсе файлы на месте")
PY

echo
echo "== 4/4. Проверка =="
LTX_MODEL_DIR="$MODEL_DIR" PYTHONPATH="$PWD" "$PY" - <<'PY'
from ltx_app.config import check_models
status = check_models()
print(f"найдено {sum(1 for *_, ok, _ in [(0,0,i[2],0) for i in status.items] if ok)} из {len(status.items)}, "
      f"объём {status.total_gb:.1f} ГБ")
if not status.ok:
    print("не хватает:")
    for name in status.missing:
        print("  -", name)
    raise SystemExit(1)
print("готово")
PY

cat <<EOF

Установка завершена.

  Веб-интерфейс:   LTX_PYTHON=$PY python app.py     → http://127.0.0.1:7860
  Командная строка: LTX_PYTHON=$PY python -m ltx_app.cli --prompt "закат над морем" --seconds 5
  Ноутбук (molab):  marimo edit notebook_app.py

Если запускаешь из другого окружения, укажи интерпретатор:
  export LTX_PYTHON=$PY
EOF
