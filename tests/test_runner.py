"""Проверки логики без GPU и без весов: сетка кадров, сборка команды, ошибки окружения.

Запуск:  python tests/test_runner.py
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from ltx_app import runner
from ltx_app.config import MODEL_FILES, MODEL_FLAGS
from ltx_app.runner import (
    GenRequest,
    SetupError,
    build_command,
    check_ready,
    frames_to_seconds,
    generate,
    snap_frames,
)

# имена флагов в том виде, в котором их возвращает pipeline_flags (с дефисами)
FULL_HELP = {
    "--transformer-path", "--text-encoder-path", "--video-vae-path", "--audio-vae-path",
    "--spatial-upsampler-path", "--num-frames", "--frame-rate", "--height", "--width",
    "--seed", "--prompt", "--output-path", "--quantization", "--offload",
    "--chunk-pixel-frames", "--chunk-carry-frames", "--chunk-blend-frames",
}


def test_snap_frames():
    assert snap_frames(5, 24) == 121, snap_frames(5, 24)
    for seconds in (1, 2.5, 7, 12, 20, 33, 60):
        frames = snap_frames(seconds, 24)
        assert (frames - 1) % 8 == 0, frames
        assert frames >= 9
        assert abs(frames_to_seconds(frames, 24) - seconds) < 0.5


def test_frames_to_seconds():
    assert abs(frames_to_seconds(121, 24) - 5.0417) < 0.001


def test_every_model_has_flag():
    assert set(MODEL_FILES) == set(MODEL_FLAGS)


def test_build_command_full_flags():
    runner.FLAG_CACHE["fake-python"] = set(FULL_HELP)
    req = GenRequest(prompt="закат над морем", duration_s=5, seed=7)
    cmd, notes = build_command(req, python="fake-python")

    assert cmd[0] == "fake-python"
    assert "-m" in cmd and "ltx_pipelines.distilled" in cmd
    assert cmd[cmd.index("--num-frames") + 1] == "121"
    assert cmd[cmd.index("--seed") + 1] == "7"
    assert cmd[cmd.index("--width") + 1] == "1024"
    assert cmd[cmd.index("--height") + 1] == "1536"
    assert cmd[cmd.index("--frame-rate") + 1] == "24"
    assert cmd[cmd.index("--prompt") + 1] == "закат над морем"
    out = cmd[cmd.index("--output-path") + 1]
    assert out.endswith(".mp4")
    # короткий клип — без оконной генерации
    assert "--chunk-pixel-frames" not in cmd
    assert not any("оконная" in n for n in notes)


def test_long_clip_enables_chunking():
    runner.FLAG_CACHE["fake-python"] = set(FULL_HELP)
    req = GenRequest(prompt="погоня", duration_s=20)
    cmd, notes = build_command(req, python="fake-python")
    assert "--chunk-pixel-frames" in cmd
    assert cmd[cmd.index("--chunk-pixel-frames") + 1] == "97"
    assert "--chunk-carry-frames" in cmd
    assert any("оконная" in n for n in notes)


def test_missing_flags_are_skipped():
    runner.FLAG_CACHE["fake-python"] = {"--transformer-path", "--num-frames",
                                        "--prompt", "--output-path"}
    req = GenRequest(prompt="тест", duration_s=5)
    cmd, notes = build_command(req, python="fake-python")
    assert "--width" not in cmd and "--seed" not in cmd
    assert notes, "должны быть предупреждения о пропущенных флагах"


def test_quantization_and_offload():
    runner.FLAG_CACHE["fake-python"] = set(FULL_HELP)
    req = GenRequest(prompt="тест", duration_s=5, quantization="fp8-cast", offload="cpu")
    cmd, _ = build_command(req, python="fake-python")
    assert cmd[cmd.index("--quantization") + 1] == "fp8-cast"
    assert cmd[cmd.index("--offload") + 1] == "cpu"


def test_check_ready_reports_missing_models():
    problems = check_ready()
    assert problems, "без весов check_ready обязан сообщить о проблеме"
    assert any("модели" in p or "весов" in p for p in problems)


def test_generate_without_models_raises_setup_error():
    req = GenRequest(prompt="тест")
    try:
        generate(req)
    except SetupError as exc:
        assert "setup.sh" in str(exc)
    else:
        raise AssertionError("ожидалась SetupError")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    print("\nвсе проверки пройдены")
