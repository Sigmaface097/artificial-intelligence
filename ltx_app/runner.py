"""Запуск официального LTX-2.5 CLI: сборка команды, потоковый лог, готовый mp4.

Почему через CLI, а не через Python-API: CLI — документированный стабильный интерфейс,
а внутренние классы (`ModelPaths`, `DistilledPipeline`) меняются от версии к версии.
Дополнительно мы один раз читаем `--help` и передаём только те флаги, которые реально
существуют в установленной версии, — тогда обновление LTX-2 не ломает приложение.
"""
from __future__ import annotations

import math
import random
import re
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from .config import (
    LTX_REPO,
    MODEL_FILES,
    MODEL_FLAGS,
    MODEL_ROOT,
    PIPELINE_MODULE,
    check_models,
    ensure_output_dir,
    find_python,
    pipeline_available,
)

FLAG_RE = re.compile(r"--([a-z0-9][a-z0-9-]*)")

FLAG_CACHE: dict[str, set[str]] = {}

# Нативное окно модели — 121 кадр (5 с при 24 fps); длиннее включаем оконную генерацию.
NATIVE_WINDOW_FRAMES = 121


class SetupError(RuntimeError):
    """Окружение не готово: нет модели, нет пакета, не тот интерпретатор."""


def snap_frames(seconds: float, fps: float = 24.0) -> int:
    """LTX требует число кадров вида 8k+1 (121 кадр = 5.04 с при 24 fps).

    Округляем вверх, чтобы клип был не короче запрошенной длительности.
    """
    if seconds <= 0:
        raise ValueError("длительность должна быть больше нуля")
    frames = max(9, int(round(seconds * fps)))
    return math.ceil((frames - 1) / 8) * 8 + 1


def frames_to_seconds(frames: int, fps: float = 24.0) -> float:
    return frames / fps


def pipeline_flags(python: str | None = None, timeout: int = 180) -> set[str]:
    """Множество флагов, которые поддерживает установленная версия пайплайна."""
    python = python or find_python()
    if python in FLAG_CACHE:
        return FLAG_CACHE[python]
    proc = subprocess.run(
        [python, "-m", PIPELINE_MODULE, "--help"],
        capture_output=True, text=True, timeout=timeout,
    )
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout).strip().splitlines()[-5:]
        raise SetupError(
            "не удалось получить список флагов пайплайна.\n"
            f"команда: {python} -m {PIPELINE_MODULE} --help\n"
            "вывод: " + " | ".join(tail) + "\n"
            "Проверь, что выполнен setup.sh и пакет ltx_pipelines установлен."
        )
    flags = {"--" + name for name in FLAG_RE.findall(proc.stdout)}
    if not flags:
        raise SetupError("пайплайн не вывел ни одного флага — похоже, установка неполная")
    FLAG_CACHE[python] = flags
    return flags


@dataclass
class GenRequest:
    prompt: str
    duration_s: float = 5.0
    fps: int = 24
    width: int = 1024
    height: int = 1536
    seed: int = 42
    quantization: str = "none"        # none | fp8-cast
    offload: str = "none"             # none | cpu | disk
    long_video: bool = True           # включать оконную генерацию для длинных клипов
    module: str = PIPELINE_MODULE

    def frames(self) -> int:
        return snap_frames(self.duration_s, self.fps)


@dataclass
class GenResult:
    path: Path
    command: list[str]
    frames: int
    seconds: float
    elapsed: float
    notes: list[str] = field(default_factory=list)
    log: list[str] = field(default_factory=list)


def check_ready() -> list[str]:
    """Возвращает список проблем. Пустой список — всё готово."""
    problems = []
    status = check_models()
    if not status.ok:
        problems.append(
            "нет файлов модели: " + ", ".join(status.missing) +
            f"\nожидаются в {MODEL_ROOT}\nзапусти: bash setup.sh"
        )
    ok, info = pipeline_available()
    if not ok:
        problems.append(info + "\nзапусти: bash setup.sh")
    return problems


def build_command(req: GenRequest, python: str | None = None) -> tuple[list[str], list[str]]:
    """Собирает argv для официального CLI. Возвращает (команда, предупреждения)."""
    python = python or find_python()
    flags = pipeline_flags(python)
    notes: list[str] = []
    out_path = ensure_output_dir() / (
        f"ltx_{datetime.now().strftime('%Y%m%d_%H%M%S')}_seed{req.seed}.mp4"
    )

    cmd = [python, "-m", req.module]
    for key, rel in MODEL_FILES.items():
        flag = MODEL_FLAGS[key]
        if flag not in flags:
            notes.append(f"в этой версии нет флага {flag} — пропущен")
            continue
        cmd += [flag, str(MODEL_ROOT / rel)]

    frames = req.frames()
    cmd += ["--num-frames", str(frames)]
    if "--seed" in flags:
        cmd += ["--seed", str(req.seed)]
    if "--width" in flags and "--height" in flags:
        cmd += ["--width", str(req.width), "--height", str(req.height)]
    else:
        notes.append("флаги размера не поддерживаются — используется размер по умолчанию")
    if "--frame-rate" in flags:
        cmd += ["--frame-rate", str(req.fps)]

    if req.quantization != "none":
        if "--quantization" in flags:
            cmd += ["--quantization", req.quantization]
        else:
            notes.append("квантизация недоступна в этой версии")
    if req.offload != "none":
        if "--offload" in flags:
            cmd += ["--offload", req.offload]
        else:
            notes.append("offload недоступен в этой версии")

    # длинные клипы: оконная генерация со склейкой
    if req.long_video and frames > NATIVE_WINDOW_FRAMES and "--chunk-pixel-frames" in flags:
        cmd += ["--chunk-pixel-frames", "97"]
        if "--chunk-carry-frames" in flags:
            cmd += ["--chunk-carry-frames", "25"]
        notes.append(
            f"клип длиннее нативного окна ({NATIVE_WINDOW_FRAMES} кадров): включена оконная генерация "
            f"({frames} кадров ≈ {frames_to_seconds(frames, req.fps):.1f} с)"
        )

    cmd += ["--output-path", str(out_path), "--prompt", req.prompt]
    return cmd, notes


def generate(req: GenRequest, on_log=None, timeout: float | None = None) -> GenResult:
    """Запускает генерацию, стримит лог через on_log(строка) и возвращает результат."""
    problems = check_ready()
    if problems:
        raise SetupError("\n\n".join(problems))
    if not req.prompt.strip():
        raise ValueError("промпт пустой")

    cmd, notes = build_command(req)
    for note in notes:
        if on_log:
            on_log(f"[i] {note}")

    started = time.time()
    log: list[str] = []
    env_note = f"[i] запуск: {' '.join(cmd[:6])} ... (всего {len(cmd)} аргументов)"
    log.append(env_note)
    if on_log:
        on_log(env_note)

    proc = subprocess.Popen(
        cmd, cwd=str(LTX_REPO) if LTX_REPO.is_dir() else None,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        line = line.rstrip("\n")
        log.append(line)
        if on_log:
            on_log(line)
        if timeout and time.time() - started > timeout:
            proc.kill()
            raise TimeoutError(f"генерация превысила лимит {timeout} с")
    code = proc.wait()
    if code != 0:
        tail = "\n".join(log[-25:])
        raise RuntimeError(f"пайплайн завершился с кодом {code}.\nПоследние строки:\n{tail}")

    out = Path(cmd[cmd.index("--output-path") + 1])
    if not out.is_file():
        raise RuntimeError(
            "пайплайн сообщил об успехе, но файл не создан: " + str(out)
        )
    return GenResult(path=out, command=cmd, frames=req.frames(),
                    seconds=frames_to_seconds(req.frames(), req.fps),
                    elapsed=time.time() - started, notes=notes, log=log)


def random_seed() -> int:
    return random.randint(0, 2 ** 31 - 1)
