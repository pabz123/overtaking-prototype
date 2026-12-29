"""Convert detector/tracker results to tabular rows and read/write track CSV files."""

from __future__ import annotations

import csv
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

COLUMNS: tuple[str, ...] = (
    "frame_idx",
    "t_pos_msec",
    "t_fps",
    "track_id",
    "class_name",
    "conf",
    "x1",
    "y1",
    "x2",
    "y2",
    "box_width_px",
    "box_height_px",
    "image_w",
    "image_h",
)

_INT_FIELDS = {"frame_idx", "image_w", "image_h"}
_FLOAT_FIELDS = {
    "t_pos_msec",
    "t_fps",
    "conf",
    "x1",
    "y1",
    "x2",
    "y2",
    "box_width_px",
    "box_height_px",
}


def _to_numpy(array_like: Any) -> np.ndarray:
    """Convert a PyTorch tensor, numpy array, or sequence to a numpy ndarray."""
    obj = array_like
    if hasattr(obj, "cpu"):
        obj = obj.cpu()
    if hasattr(obj, "numpy"):
        obj = obj.numpy()
    return np.asarray(obj)


def _resolve_class_name(names: Any, cls_id: int) -> str:
    """Look up a class name by integer ID from a dict or sequence."""
    if isinstance(names, Mapping):
        if cls_id in names:
            return str(names[cls_id])
        if str(cls_id) in names:
            return str(names[str(cls_id)])
    elif isinstance(names, Sequence) and not isinstance(names, (str, bytes)):
        if 0 <= cls_id < len(names):
            return str(names[cls_id])
    return str(cls_id)


def rows_from_result(
    result: Any,
    frame_idx: int,
    t_pos_msec: float,
    t_fps: float,
    image_w: int,
    image_h: int,
) -> list[dict[str, Any]]:
    """Extract per-detection rows in original-image pixel coordinates from a result.

    Parameters
    ----------
    result : Any
        Ultralytics ``Results`` object (or compatible object with ``boxes`` and
        ``names`` attributes). ``boxes`` must expose ``xyxy``, ``cls``, ``conf``,
        and optional ``id``, as either tensors (supporting ``.cpu().numpy()``) or
        plain numpy arrays, with ``xyxy`` in original-image pixel coordinates.
    frame_idx : int
        Zero-based frame index in the video.
    t_pos_msec : float
        Frame timestamp in milliseconds from ``cv2.CAP_PROP_POS_MSEC``.
    t_fps : float
        Frame timestamp in seconds computed as ``frame_idx / fps``.
    image_w : int
        Original frame width in pixels.
    image_h : int
        Original frame height in pixels.

    Returns
    -------
    list[dict[str, Any]]
        List of row dictionaries with keys matching :data:`COLUMNS`.
    """
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return []

    xyxy = _to_numpy(boxes.xyxy)
    if xyxy.size == 0:
        return []
    xyxy = xyxy.reshape(-1, 4)

    classes = _to_numpy(boxes.cls).reshape(-1)
    confs = _to_numpy(boxes.conf).reshape(-1)
    raw_ids = getattr(boxes, "id", None)
    ids = None if raw_ids is None else _to_numpy(raw_ids).reshape(-1)
    names = getattr(result, "names", {})

    rows: list[dict[str, Any]] = []
    for i in range(xyxy.shape[0]):
        x1 = float(xyxy[i, 0])
        y1 = float(xyxy[i, 1])
        x2 = float(xyxy[i, 2])
        y2 = float(xyxy[i, 3])
        cls_id = int(classes[i])

        track_id: int | None
        if ids is None or i >= len(ids) or not np.isfinite(float(ids[i])):
            track_id = None
        else:
            track_id = int(ids[i])

        rows.append(
            {
                "frame_idx": int(frame_idx),
                "t_pos_msec": float(t_pos_msec),
                "t_fps": float(t_fps),
                "track_id": track_id,
                "class_name": _resolve_class_name(names, cls_id),
                "conf": float(confs[i]),
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "box_width_px": x2 - x1,
                "box_height_px": y2 - y1,
                "image_w": int(image_w),
                "image_h": int(image_h),
            }
        )
    return rows


def write_csv(rows: Sequence[Mapping[str, Any]], path: str | Path) -> Path:
    """Write detection/track rows to a CSV file with the standard column schema.

    Parameters
    ----------
    rows : Sequence[Mapping[str, Any]]
        Rows as returned by :func:`rows_from_result`.
    path : str or pathlib.Path
        Output CSV file path.

    Returns
    -------
    pathlib.Path
        Path to the written CSV file.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(COLUMNS))
        writer.writeheader()
        for row in rows:
            serialised = {
                col: ("" if row.get(col) is None else row[col]) for col in COLUMNS
            }
            writer.writerow(serialised)
    return out_path


def read_csv(path: str | Path) -> list[dict[str, Any]]:
    """Read detection/track rows back from a CSV file written by :func:`write_csv`.

    Parameters
    ----------
    path : str or pathlib.Path
        Input CSV file path.

    Returns
    -------
    list[dict[str, Any]]
        Parsed row dictionaries with numeric fields restored to ``int``/``float``
        and empty ``track_id`` values restored to ``None``.
    """
    in_path = Path(path)
    rows: list[dict[str, Any]] = []
    with in_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for raw_row in reader:
            parsed: dict[str, Any] = {}
            for col in COLUMNS:
                val = raw_row[col]
                if col == "track_id":
                    parsed[col] = None if val == "" else int(val)
                elif col in _INT_FIELDS:
                    parsed[col] = int(val)
                elif col in _FLOAT_FIELDS:
                    parsed[col] = float(val)
                else:
                    parsed[col] = val
            rows.append(parsed)
    return rows
