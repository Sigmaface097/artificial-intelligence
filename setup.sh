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
DL_ARGS=(--dest "$MODEL_DIR")
if [ -n "${HF_TOKEN:-}" ]; then DL_ARGS+=(--token "$HF_TOKEN"); fi
"$PY" -m ltx_app.download "${DL_ARGS[@]}"

echo "== 4/4. Проверка =="
LTX_MODEL_DIR="$MODEL_DIR" PYTHONPATH="$PWD" "$PY" - <<'CHECK'
from ltx_app.config import check_models

status = check_models()
found = sum(1 for _, _, ok, _ in status.items if ok)
print(f"найдено файлов: {found} из {len(status.items)}, объём {status.total_gb:.1f} ГБ")
if not status.ok:
    print("не хватает:")
    for name in status.missing:
        print("  -", name)
    raise SystemExit("установка неполная — повтори setup.sh")
print("готово")
CHECK

cat <<EOF

Установка завершена.

  Веб-интерфейс:   LTX_PYTHON=$PY python app.py     → http://127.0.0.1:7860
  Командная строка: LTX_PYTHON=$PY python -m ltx_app.cli --prompt "закат над морем" --seconds 5
  Ноутбук (molab):  marimo edit notebook_app.py

Если запускаешь из другого окружения, укажи интерпретатор:
  export LTX_PYTHON=$PY
EOF
