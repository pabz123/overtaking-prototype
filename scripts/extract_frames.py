"""Extract every Nth frame from a calibration video as JPEG images."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2


def extract_frames(
    video_path: str | Path,
    out_dir: str | Path,
    every: int = 15,
) -> tuple[int, tuple[int, int] | None]:
    """Save every ``every``-th frame of a video to ``out_dir`` as JPEG files.

    Parameters
    ----------
    video_path : str or pathlib.Path
        Path to the source video file.
    out_dir : str or pathlib.Path
        Directory where JPEG frames will be written.
    every : int, optional
        Frame sampling stride (must be >= 1). Defaults to 15.

    Returns
    -------
    tuple[int, tuple[int, int] | None]
        ``(saved_count, frame_size)`` where ``frame_size`` is
        ``(width_px, height_px)`` in pixels or ``None`` if no frames were read.

    Raises
    ------
    ValueError
        If ``every < 1``.
    RuntimeError
        If the video file cannot be opened.
    """
    if every < 1:
        raise ValueError(f"every must be at least 1, got {every}")

    src = Path(video_path)
    dst = Path(out_dir)
    dst.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {src}")

    saved = 0
    frame_idx = 0
    frame_size: tuple[int, int] | None = None
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if frame_size is None:
                frame_size = (int(frame.shape[1]), int(frame.shape[0]))
            if frame_idx % every == 0:
                out_file = dst / f"frame_{frame_idx:06d}.jpg"
                if not cv2.imwrite(str(out_file), frame):
                    raise RuntimeError(f"Failed to write frame to {out_file}")
                saved += 1
            frame_idx += 1
    finally:
        cap.release()

    return saved, frame_size


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for frame extraction."""
    parser = argparse.ArgumentParser(
        description="Save every Nth frame from a video as JPEG images."
    )
    parser.add_argument("--video", required=True, help="Path to the input video file.")
    parser.add_argument("--out-dir", required=True, help="Output directory for JPEG frames.")
    parser.add_argument(
        "--every",
        type=int,
        default=15,
        help="Save every Nth frame (default: 15).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point for extracting calibration frames from a video."""
    args = build_parser().parse_args(argv)
    try:
        saved, frame_size = extract_frames(
            video_path=args.video,
            out_dir=args.out_dir,
            every=args.every,
        )
    except (ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if frame_size is None:
        print(f"Saved 0 frames (no readable frames in {args.video}).")
    else:
        width_px, height_px = frame_size
        print(
            f"Saved {saved} frames (frame size: {width_px}x{height_px} px) "
            f"to {args.out_dir}."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
