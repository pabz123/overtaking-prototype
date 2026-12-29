"""Add monocular distance estimates and uncertainties to detection/track tables."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from overtake._validation import require_non_negative, require_positive
from overtake.distance.width_distance import distance_from_width, distance_sigma


def load_class_widths(path: str | Path) -> dict[str, float]:
    """Load nominal vehicle widths (in metres) from a YAML mapping file.

    Parameters
    ----------
    path : str or pathlib.Path
        Path to a YAML file mapping class names (e.g. ``"car"``) to real-world
        widths in metres.

    Returns
    -------
    dict[str, float]
        Mapping of class name to positive width in metres.

    Raises
    ------
    ValueError
        If the YAML content is not a mapping or any width is missing,
        non-numeric, non-finite, or non-positive.
    """
    yaml_path = Path(path)
    loaded = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(
            f"Class widths file {yaml_path} must be a YAML mapping, "
            f"got {type(loaded).__name__}"
        )

    widths: dict[str, float] = {}
    for cls_name, raw_width in loaded.items():
        if raw_width is None or isinstance(raw_width, bool):
            raise ValueError(
                f"Width for class {cls_name!r} must be a positive number, got {raw_width!r}"
            )
        try:
            width_m = require_positive(float(raw_width), f"width for class {cls_name!r}")
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Width for class {cls_name!r} must be finite and strictly positive, "
                f"got {raw_width!r}"
            ) from exc
        widths[str(cls_name)] = width_m
    return widths


def add_distance(
    rows: Sequence[Mapping[str, Any]],
    focal_px: float,
    class_widths: Mapping[str, float],
    box_sigma_px: float = 1.0,
    width_override_m: float | None = None,
) -> list[dict[str, Any]]:
    """Return new row dicts augmented with pinhole distance and 1-sigma uncertainty.

    Never mutates input rows. For each row, adds ``width_used_m``,
    ``distance_m``, and ``distance_sigma_m`` using
    :func:`overtake.distance.width_distance.distance_from_width` and
    :func:`overtake.distance.width_distance.distance_sigma`. Rows whose class
    is absent from ``class_widths`` (when ``width_override_m`` is ``None``) or
    whose ``box_width_px`` is non-positive/missing receive ``None`` for all
    three new keys without raising.

    Parameters
    ----------
    rows : Sequence[Mapping[str, Any]]
        Track/detection row mappings containing ``class_name`` and
        ``box_width_px``.
    focal_px : float
        Camera focal length in pixels (must be > 0).
    class_widths : Mapping[str, float]
        Mapping of class name to nominal real-world vehicle width in metres.
    box_sigma_px : float, optional
        Assumed bounding-box width standard deviation in pixels (must be >= 0).
        Defaults to 1.0.
    width_override_m : float or None, optional
        If provided, use this measured vehicle width in metres for every row
        instead of looking up ``class_widths``.

    Returns
    -------
    list[dict[str, Any]]
        New list of new dictionaries with ``width_used_m``, ``distance_m``,
        and ``distance_sigma_m`` added.

    Raises
    ------
    ValueError
        If ``focal_px`` or ``width_override_m`` is non-positive, or
        ``box_sigma_px`` is negative.
    """
    f_px = require_positive(focal_px, "focal_px")
    sigma_w = require_non_negative(box_sigma_px, "box_sigma_px")
    override_m = (
        None
        if width_override_m is None
        else require_positive(width_override_m, "width_override_m")
    )

    out: list[dict[str, Any]] = []
    for row in rows:
        new_row = dict(row)

        if override_m is not None:
            width_m: float | None = override_m
        else:
            cls_name = new_row.get("class_name")
            raw_w = class_widths.get(cls_name) if cls_name is not None else None
            if raw_w is None or not np.isfinite(float(raw_w)) or float(raw_w) <= 0.0:
                width_m = None
            else:
                width_m = float(raw_w)

        raw_box_w = new_row.get("box_width_px")
        box_w_valid = (
            raw_box_w is not None
            and not isinstance(raw_box_w, bool)
            and np.isfinite(float(raw_box_w))
            and float(raw_box_w) > 0.0
        )

        if width_m is None or not box_w_valid:
            new_row["width_used_m"] = None
            new_row["distance_m"] = None
            new_row["distance_sigma_m"] = None
        else:
            dist_m = distance_from_width(float(raw_box_w), width_m, f_px)
            dist_sig_m = distance_sigma(dist_m, sigma_w, width_m, f_px)
            new_row["width_used_m"] = width_m
            new_row["distance_m"] = dist_m
            new_row["distance_sigma_m"] = dist_sig_m

        out.append(new_row)
    return out
