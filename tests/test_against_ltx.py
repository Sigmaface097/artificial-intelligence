"""Сверка нашей команды с настоящим парсером LTX-2.

Запуск (нужен склонированный LTX-2 и его зависимости):

    LTX_REPO_DIR=./LTX-2 python tests/test_against_ltx.py

Если репозитория нет, проверка честно пропускается: она не входит в обычный прогон.
"""
from __future__ import annotations

import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

REPO = pathlib.Path(os.environ.get("LTX_REPO_DIR", ROOT / "LTX-2")).expanduser()
PIPELINES = REPO / "packages" / "ltx-pipelines" / "src"
CORE = REPO / "packages" / "ltx-core" / "src"

if not PIPELINES.is_dir():
    print(f"пропущено: нет {PIPELINES}\n"
          "склонируй LTX-2 (bash setup.sh) и повтори с LTX_REPO_DIR=./LTX-2")
    raise SystemExit(0)

sys.path.insert(0, str(PIPELINES))
sys.path.insert(0, str(CORE))

from ltx_pipelines.utils.args import (  # noqa: E402
    add_chunk_layout_args,
    add_generated_keyframes_arg,
    add_keyframe_decode_arg,
    default_2_stage_distilled_arg_parser,
    resolve_cli_params,
)

from ltx_app import runner  # noqa: E402
from ltx_app.runner import GenRequest, build_command  # noqa: E402


def real_parser(argv: list[str]):
    """Тот же парсер, что строит ltx_pipelines.distilled.main()."""
    saved = sys.argv
    sys.argv = ["distilled.py", *argv]
    try:
        params = resolve_cli_params(distilled=True)
        return add_chunk_layout_args(
            add_keyframe_decode_arg(
                add_generated_keyframes_arg(
                    default_2_stage_distilled_arg_parser(params=params, supports_auto_duration=True)
                )
            )
        )
    finally:
        sys.argv = saved


def check(req: GenRequest, expected_frames: int, chunked: bool) -> None:
    cmd, notes = build_command(req, python=sys.executable)
    argv = cmd[cmd.index("-m") + 2:]  # всё после "python -m ltx_pipelines.distilled"

    parser = real_parser(argv)
    args = parser.parse_args(argv)  # упадёт, если флаг незнаком или значение неверно

    assert args.num_frames == expected_frames, (args.num_frames, expected_frames)
    assert (args.width, args.height) == (req.width, req.height), (args.width, args.height)
    assert abs(args.frame_rate - req.fps) < 1e-6, args.frame_rate
    assert args.prompt == req.prompt, args.prompt
    assert args.output_path == cmd[cmd.index("--output-path") + 1]
    assert args.transformer_path and args.text_encoder_path and args.video_vae_path
    assert args.audio_vae_path and args.spatial_upsampler_path

    # argparse уже проверил значения по choices; сверяем, что до парсера дошло именно наше
    if req.quantization != "none":
        assert req.quantization in argv, argv
        assert args.quantization is not None, "квантизация не применилась"
    if req.offload != "none":
        assert argv[argv.index("--offload") + 1] == req.offload, argv
        # dest у этого флага — offload_mode
        assert getattr(args, "offload_mode", None) is not None, "offload не применился"

    has_chunk = "--chunk-pixel-frames" in argv
    assert has_chunk == chunked, (has_chunk, chunked, notes)
    if chunked:
        assert args.chunk_pixel_frames == 97
        assert args.chunk_carry_frames == 25
    print(f"ok {req.duration_s:>4} с → {expected_frames:>4} кадров, "
          f"{req.width}×{req.height}, оконная={has_chunk}")


def main() -> None:
    runner.FLAG_CACHE.clear()  # берём флаги из настоящего --help
    flags = runner.pipeline_flags(sys.executable)
    print(f"флагов в установленной версии: {len(flags)}")
    for must in ("--transformer-path", "--num-frames", "--output-path", "--prompt",
                 "--seed", "--width", "--height", "--frame-rate"):
        assert must in flags, f"нет обязательного флага {must}"

    check(GenRequest(prompt="закат над морем", duration_s=5, seed=7), 121, False)
    check(GenRequest(prompt="погоня по городу", duration_s=20, seed=1,
                     width=768, height=1280, fps=24), 481, True)
    check(GenRequest(prompt="робот играет на пианино", duration_s=12,
                     quantization="fp8-cast", offload="cpu"), 289, True)
    check(GenRequest(prompt="космос, 4K", duration_s=20, width=2176, height=3840,
                     quantization="fp8-cast", offload="disk"), 481, True)
    print("\nнаша команда полностью совпадает с настоящим парсером LTX-2")


if __name__ == "__main__":
    main()
