"""One-command pipeline: detection/tracking -> closing speed -> demo overlay video."""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent


def build_commands(
    video: str | Path,
    name: str,
    imgsz: int = 640,
    width_m: float | None = None,
    true_closing_speed: float | None = None,
    results_dir: str | Path = "data/results",
    time_col: str = "t_fps",
    no_demo: bool = False,
) -> tuple[list[tuple[str, list[str]]], dict[str, Path]]:
    """Construct the ordered subprocess commands and output paths for the pipeline."""
    res_dir = Path(results_dir)
    stem = f"{name}__{imgsz}"

    tracks_csv = res_dir / f"{stem}.csv"
    enriched_csv = res_dir / "enriched" / f"{stem}.csv"
    plot_png = res_dir / "plots" / f"{stem}.png"
    demo_mp4 = res_dir / "demo" / f"{stem}.mp4"

    detect_cmd = [
        sys.executable,
        str(SCRIPTS_DIR / "run_detection.py"),
        "--video",
        str(video),
        "--out",
        str(tracks_csv),
        "--imgsz",
        str(imgsz),
    ]

    speed_cmd = [
        sys.executable,
        str(SCRIPTS_DIR / "run_closing_speed.py"),
        "--tracks",
        str(tracks_csv),
        "--out",
        str(enriched_csv),
        "--plot",
        str(plot_png),
        "--time-col",
        time_col,
    ]
    if width_m is not None:
        speed_cmd.extend(["--width-m", str(width_m)])
    if true_closing_speed is not None:
        speed_cmd.extend(["--true-closing-speed", str(true_closing_speed)])

    steps: list[tuple[str, list[str]]] = [
        ("Detection and tracking", detect_cmd),
        ("Distance and closing speed", speed_cmd),
    ]
    outputs: dict[str, Path] = {
        "tracks_csv": tracks_csv,
        "enriched_csv": enriched_csv,
        "plot_png": plot_png,
    }

    if not no_demo:
        demo_cmd = [
            sys.executable,
            str(SCRIPTS_DIR / "make_demo_video.py"),
            "--video",
            str(video),
            "--enriched-csv",
            str(enriched_csv),
            "--out",
            str(demo_mp4),
        ]
        steps.append(("Demo overlay video", demo_cmd))
        outputs["demo_mp4"] = demo_mp4

    return steps, outputs


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for the end-to-end clip pipeline."""
    parser = argparse.ArgumentParser(
        description="Run detection, closing-speed estimation, and demo overlay video on a clip."
    )
    parser.add_argument("--video", required=True, help="Input video file path.")
    parser.add_argument(
        "--name",
        required=True,
        help="Clip name used as <name>__<imgsz> for output files.",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="YOLO detector input size in pixels (default: 640).",
    )
    parser.add_argument(
        "--width-m",
        type=float,
        default=None,
        help="Optional measured vehicle width in metres (passed to run_closing_speed.py).",
    )
    parser.add_argument(
        "--true-closing-speed",
        type=float,
        default=None,
        help="Optional reference closing speed in m/s (passed to run_closing_speed.py).",
    )
    parser.add_argument(
        "--results-dir",
        default="data/results",
        help="Base directory for pipeline outputs (default: data/results).",
    )
    parser.add_argument(
        "--time-col",
        default="t_fps",
        help="Timestamp column passed to run_closing_speed.py (default: t_fps).",
    )
    parser.add_argument(
        "--no-demo",
        action="store_true",
        help="Skip rendering the annotated demo video.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the commands without running them.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point for the one-command clip pipeline."""
    args = build_parser().parse_args(argv)
    if args.imgsz <= 0:
        print(f"ERROR: --imgsz must be positive, got {args.imgsz}", file=sys.stderr)
        return 1

    steps, outputs = build_commands(
        video=args.video,
        name=args.name,
        imgsz=args.imgsz,
        width_m=args.width_m,
        true_closing_speed=args.true_closing_speed,
        results_dir=args.results_dir,
        time_col=args.time_col,
        no_demo=args.no_demo,
    )

    total = len(steps)
    for idx, (label, cmd) in enumerate(steps, start=1):
        prefix = "[DRY RUN] " if args.dry_run else ""
        print(f"\n{prefix}[{idx}/{total}] {label}:")
        print(f"  {shlex.join(cmd)}")
        if args.dry_run:
            continue
        try:
            subprocess.run(cmd, check=True)
        except subprocess.CalledProcessError as exc:
            print(
                f"ERROR: Step {idx}/{total} ({label}) failed with exit code {exc.returncode}.",
                file=sys.stderr,
            )
            return exc.returncode or 1

    if args.dry_run:
        print("\nDry run complete. Planned output files:")
    else:
        print("\nPipeline complete. Files written:")
    for key, path in outputs.items():
        print(f"  {key:<14}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
