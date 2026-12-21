"""Генерация без интерфейса — удобно для скриптов и проверки.

    python -m ltx_app.cli --prompt "закат над морем" --seconds 5
"""
from __future__ import annotations

import argparse
import sys

from .config import RESOLUTIONS
from .runner import GenRequest, SetupError, frames_to_seconds, generate, random_seed, snap_frames


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="LTX-2.5: текст → видео со звуком")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--resolution", default=list(RESOLUTIONS)[0], choices=list(RESOLUTIONS))
    ap.add_argument("--seed", type=int, default=None, help="по умолчанию случайный")
    ap.add_argument("--quantization", default="none", choices=["none", "fp8-cast"])
    ap.add_argument("--offload", default="none", choices=["none", "cpu", "disk"])
    ap.add_argument("--no-chunk", action="store_true", help="отключить оконную генерацию")
    ap.add_argument("--dry-run", action="store_true", help="только показать команду")
    args = ap.parse_args(argv)

    width, height = RESOLUTIONS[args.resolution]
    req = GenRequest(
        prompt=args.prompt,
        duration_s=args.seconds,
        fps=args.fps,
        width=width,
        height=height,
        seed=args.seed if args.seed is not None else random_seed(),
        quantization=args.quantization,
        offload=args.offload,
        long_video=not args.no_chunk,
    )

    frames = snap_frames(args.seconds, args.fps)
    print(f"кадров: {frames} ≈ {frames_to_seconds(frames, args.fps):.2f} с, "
          f"разрешение {width}×{height}, seed {req.seed}")

    if args.dry_run:
        from .runner import build_command
        try:
            cmd, notes = build_command(req)
        except SetupError as exc:
            print("\nОкружение не готово:", file=sys.stderr)
            print(exc, file=sys.stderr)
            return 2
        print("команда:", " ".join(cmd))
        for note in notes:
            print("замечание:", note)
        return 0

    try:
        result = generate(req, on_log=lambda line: print(line, flush=True))
    except SetupError as exc:
        print("\nОкружение не готово:", file=sys.stderr)
        print(exc, file=sys.stderr)
        return 2
    except (RuntimeError, ValueError) as exc:
        print(f"\nОшибка генерации: {exc}", file=sys.stderr)
        return 1

    print(f"\nготово: {result.path} ({result.elapsed:.0f} с)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
