"""Run YOLO vehicle detection and ByteTrack tracking over a video file."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from overtake.detection.detector import Detector
from overtake.tracking.track_table import rows_from_result, write_csv


def _draw_annotations(frame_bgr: np.ndarray, rows: list[dict[str, Any]]) -> np.ndarray:
    """Draw bounding boxes, class names, confidences, and track IDs onto a frame copy."""
    annotated = frame_bgr.copy()
    for row in rows:
        pt1 = (int(round(row["x1"])), int(round(row["y1"])))
        pt2 = (int(round(row["x2"])), int(round(row["y2"])))
        cv2.rectangle(annotated, pt1, pt2, (0, 220, 0), 2)

        tid = row["track_id"]
        id_prefix = f"ID {tid} " if tid is not None else ""
        label = f"{id_prefix}{row['class_name']} {row['conf']:.2f}"
        text_y = max(18, pt1[1] - 6)
        cv2.putText(
            annotated,
            label,
            (pt1[0], text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 220, 0),
            2,
            cv2.LINE_AA,
        )
    return annotated


def run_video_detection(
    video_path: str | Path,
    out_csv: str | Path,
    model_path: str | Path = "yolo26n.pt",
    imgsz: int = 640,
    conf: float = 0.25,
    annotate_path: str | Path | None = None,
    detector: Any | None = None,
) -> dict[str, Any]:
    """Process a video frame-by-frame, saving tracked vehicle boxes to CSV.

    Records both ``t_pos_msec`` (from ``cv2.CAP_PROP_POS_MSEC``) and ``t_fps``
    (``frame_idx / fps`` in seconds) for each frame to accommodate variable
    frame-rate smartphone videos.

    Parameters
    ----------
    video_path : str or pathlib.Path
        Input video file path.
    out_csv : str or pathlib.Path
        Destination CSV file path.
    model_path : str or pathlib.Path, optional
        YOLO model weights path (ignored if ``detector`` is supplied).
    imgsz : int, optional
        Detector input size in pixels. Defaults to 640.
    conf : float, optional
        Confidence threshold. Defaults to 0.25.
    annotate_path : str or pathlib.Path or None, optional
        Optional output ``.mp4`` file path for annotated video frames.
    detector : Any or None, optional
        Optional pre-constructed detector implementing ``track_frame(frame_bgr)``.

    Returns
    -------
    dict[str, Any]
        Summary dictionary with ``frames_processed``, ``total_rows``,
        ``mean_inference_ms``, and ``effective_fps``.
    """
    src = Path(video_path)
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {src}")

    active_detector = (
        detector
        if detector is not None
        else Detector(model_path=model_path, imgsz=imgsz, conf=conf)
    )

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    has_valid_fps = np.isfinite(fps) and fps > 0.0
    writer_fps = fps if has_valid_fps else 30.0
    writer: cv2.VideoWriter | None = None

    all_rows: list[dict[str, Any]] = []
    frame_idx = 0
    total_infer_s = 0.0
    wall_start = time.perf_counter()

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            t_pos_msec = float(cap.get(cv2.CAP_PROP_POS_MSEC))
            t_fps = float(frame_idx / fps) if has_valid_fps else float("nan")
            image_h, image_w = int(frame.shape[0]), int(frame.shape[1])

            t0 = time.perf_counter()
            result = active_detector.track_frame(frame)
            total_infer_s += time.perf_counter() - t0

            frame_rows = rows_from_result(
                result=result,
                frame_idx=frame_idx,
                t_pos_msec=t_pos_msec,
                t_fps=t_fps,
                image_w=image_w,
                image_h=image_h,
            )
            all_rows.extend(frame_rows)

            if annotate_path is not None:
                if writer is None:
                    ann_dst = Path(annotate_path)
                    ann_dst.parent.mkdir(parents=True, exist_ok=True)
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(
                        str(ann_dst), fourcc, writer_fps, (image_w, image_h)
                    )
                    if not writer.isOpened():
                        raise RuntimeError(
                            f"Could not open annotated video writer at {ann_dst}"
                        )
                writer.write(_draw_annotations(frame, frame_rows))

            frame_idx += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    wall_elapsed_s = time.perf_counter() - wall_start
    write_csv(all_rows, out_csv)

    mean_inference_ms = (total_infer_s / frame_idx * 1000.0) if frame_idx > 0 else 0.0
    effective_fps = (frame_idx / wall_elapsed_s) if wall_elapsed_s > 0.0 else 0.0

    return {
        "frames_processed": frame_idx,
        "total_rows": len(all_rows),
        "mean_inference_ms": mean_inference_ms,
        "effective_fps": effective_fps,
    }


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for video vehicle detection and tracking."""
    parser = argparse.ArgumentParser(
        description="Run YOLO vehicle detection and ByteTrack tracking on a video."
    )
    parser.add_argument("--video", required=True, help="Input video file path.")
    parser.add_argument("--out", required=True, help="Output CSV path.")
    parser.add_argument(
        "--model",
        default="yolo26n.pt",
        help="Path to YOLO model weights (default: yolo26n.pt).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Detector input image size in pixels (default: 640).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Minimum detection confidence threshold (default: 0.25).",
    )
    parser.add_argument(
        "--annotate",
        default=None,
        help="Optional output .mp4 path with bounding boxes and track IDs drawn.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point for running detection and tracking on a video file."""
    args = build_parser().parse_args(argv)
    try:
        summary = run_video_detection(
            video_path=args.video,
            out_csv=args.out,
            model_path=args.model,
            imgsz=args.imgsz,
            conf=args.conf,
            annotate_path=args.annotate,
        )
    except (ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(f"Frames processed:    {summary['frames_processed']}")
    print(f"Total rows:          {summary['total_rows']}")
    print(f"Mean inference time: {summary['mean_inference_ms']:.2f} ms/frame")
    print(f"Effective FPS:       {summary['effective_fps']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
