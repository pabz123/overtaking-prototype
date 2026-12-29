"""YOLO vehicle detection and tracking wrapper (CPU-only)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from ultralytics import YOLO

from overtake._validation import require_positive

DEFAULT_CLASS_NAMES: tuple[str, ...] = ("car", "motorcycle", "bus", "truck")


def map_class_names_to_ids(
    model_names: Mapping[int, str] | Sequence[str],
    class_names: Sequence[str],
) -> list[int]:
    """Map requested class names to integer class IDs using a model's ``names`` table.

    Parameters
    ----------
    model_names : Mapping[int, str] or Sequence[str]
        Class ID-to-name mapping from an Ultralytics model (``model.names``).
    class_names : Sequence[str]
        Target class names to keep (e.g. ``["car", "motorcycle", "bus", "truck"]``).

    Returns
    -------
    list[int]
        Integer class IDs corresponding to ``class_names``, in requested order
        with duplicates removed.

    Raises
    ------
    ValueError
        If ``class_names`` is empty or any requested class name is not present
        in ``model_names``.
    """
    if not class_names:
        raise ValueError("class_names must not be empty")

    if isinstance(model_names, Mapping):
        name_to_id = {str(name): int(cls_id) for cls_id, name in model_names.items()}
    else:
        name_to_id = {str(name): idx for idx, name in enumerate(model_names)}

    missing = [name for name in class_names if name not in name_to_id]
    if missing:
        raise ValueError(
            f"Unknown class name(s) {missing!r}; available names include "
            f"{sorted(name_to_id.keys())[:10]}"
        )

    ids: list[int] = []
    seen: set[int] = set()
    for name in class_names:
        cls_id = name_to_id[name]
        if cls_id not in seen:
            seen.add(cls_id)
            ids.append(cls_id)
    return ids


class Detector:
    """Thin CPU-only wrapper around Ultralytics YOLO detection + ByteTrack tracking.

    Parameters
    ----------
    model_path : str or pathlib.Path, optional
        Path to YOLO model weights. Defaults to ``"yolo26n.pt"``.
    imgsz : int, optional
        Inference input image size in pixels. Defaults to 640.
    conf : float, optional
        Minimum detection confidence threshold in ``(0, 1]``. Defaults to 0.25.
    class_names : Sequence[str] or None, optional
        Vehicle class names to detect, mapped dynamically via ``model.names``.
        Defaults to ``["car", "motorcycle", "bus", "truck"]``.
    """

    def __init__(
        self,
        model_path: str | Path = "yolo26n.pt",
        imgsz: int = 640,
        conf: float = 0.25,
        class_names: Sequence[str] | None = None,
    ) -> None:
        self.imgsz = int(require_positive(imgsz, "imgsz"))
        conf_val = float(conf)
        if not np.isfinite(conf_val) or conf_val <= 0.0 or conf_val > 1.0:
            raise ValueError(f"conf must be in (0, 1], got {conf!r}")
        self.conf = conf_val
        self.model_path = str(model_path)
        self.class_names = (
            list(DEFAULT_CLASS_NAMES) if class_names is None else list(class_names)
        )
        self.model = YOLO(self.model_path)
        self.class_ids = map_class_names_to_ids(self.model.names, self.class_names)

    def track_frame(self, frame_bgr: np.ndarray) -> Any:
        """Run CPU-only detection and ByteTrack tracking on a single BGR frame.

        Parameters
        ----------
        frame_bgr : numpy.ndarray
            Input video frame in BGR channel order, shape ``(H, W, 3)``.

        Returns
        -------
        Any
            Ultralytics ``Results`` object for the frame, with bounding boxes
            in original-image pixel coordinates.
        """
        results = self.model.track(
            frame_bgr,
            persist=True,
            tracker="bytetrack.yaml",
            imgsz=self.imgsz,
            conf=self.conf,
            classes=self.class_ids,
            device="cpu",
            verbose=False,
        )
        return results[0]
