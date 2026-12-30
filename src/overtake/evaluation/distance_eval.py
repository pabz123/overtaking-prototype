"""Evaluation helpers for static-distance field test (E2)."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from overtake._validation import require_non_negative, require_positive
from overtake.distance.estimate import add_distance
from overtake.distance.width_distance import distance_sigma


def select_main_track(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Select the rows belonging to the dominant tracked vehicle in a clip.

    Ignores rows where ``track_id`` is ``None``. Picks the single ``track_id``
    present in the largest number of frames, breaking ties by higher median
    detection confidence ``conf``.

    Parameters
    ----------
    rows : Sequence[Mapping[str, Any]]
        Track table rows for one clip.

    Returns
    -------
    list[dict[str, Any]]
        New list of copied row dictionaries for the chosen ``track_id``, or
        ``[]`` if no row has a non-``None`` ``track_id``.
    """
    grouped: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        tid = row.get("track_id")
        if tid is None:
            continue
        grouped[tid].append(dict(row))

    if not grouped:
        return []

    def _track_rank(item: tuple[Any, list[dict[str, Any]]]) -> tuple[int, float, int]:
        _, track_rows = item
        if all("frame_idx" in r for r in track_rows):
            n_frames = len({r["frame_idx"] for r in track_rows})
        else:
            n_frames = len(track_rows)
        confs = [float(r["conf"]) for r in track_rows if r.get("conf") is not None]
        median_conf = float(np.median(confs)) if confs else float("-inf")
        return (n_frames, median_conf, len(track_rows))

    _, best_rows = max(grouped.items(), key=_track_rank)
    return best_rows


def evaluate_clip(
    rows: Sequence[Mapping[str, Any]],
    true_distance_m: float,
    focal_px: float,
    class_widths: Mapping[str, float],
    measured_width_m: float | None = None,
    box_sigma_px: float = 1.0,
) -> dict[str, Any]:
    """Evaluate monocular distance estimates for a single known-distance clip.

    Selects the main track with :func:`select_main_track`, estimates per-frame
    distances using ``measured_width_m`` when provided (otherwise the nominal
    class width from ``class_widths``), and summarises bias, relative error,
    effective width, and predicted uncertainty at the true distance.

    Parameters
    ----------
    rows : Sequence[Mapping[str, Any]]
        Track table rows for the clip.
    true_distance_m : float
        Measured ground-truth distance to the target vehicle in metres (> 0).
    focal_px : float
        Camera focal length in pixels (> 0).
    class_widths : Mapping[str, float]
        Mapping of class name to nominal vehicle width in metres.
    measured_width_m : float or None, optional
        Tape-measured width of the target vehicle in metres (including mirrors).
        If ``None``, the class nominal width is used.
    box_sigma_px : float, optional
        Assumed bounding-box width standard deviation in pixels (>= 0).
        Defaults to 1.0.

    Returns
    -------
    dict[str, Any]
        Evaluation metrics dictionary with keys ``detected``, ``n_frames``,
        ``median_distance_m``, ``mean_distance_m``, ``std_distance_m``,
        ``bias_m``, ``rel_error``, ``median_box_width_px``,
        ``std_box_width_px``, ``effective_width_m``, ``width_used_m``,
        ``predicted_sigma_m``, ``median_distance_nominal_m``, and
        ``rel_error_nominal``. ``median_distance_nominal_m`` and
        ``rel_error_nominal`` are populated using the nominal class width when
        ``measured_width_m`` is provided (otherwise ``None``). When no valid
        track/estimate is available, ``detected`` is ``False``, ``n_frames``
        is ``0``, and all continuous numeric metrics are ``None``.
    """
    d_true = require_positive(true_distance_m, "true_distance_m")
    f_px = require_positive(focal_px, "focal_px")
    sigma_w = require_non_negative(box_sigma_px, "box_sigma_px")
    meas_w = (
        None
        if measured_width_m is None
        else require_positive(measured_width_m, "measured_width_m")
    )

    empty_result: dict[str, Any] = {
        "detected": False,
        "n_frames": 0,
        "median_distance_m": None,
        "mean_distance_m": None,
        "std_distance_m": None,
        "bias_m": None,
        "rel_error": None,
        "median_box_width_px": None,
        "std_box_width_px": None,
        "effective_width_m": None,
        "width_used_m": None,
        "predicted_sigma_m": None,
        "median_distance_nominal_m": None,
        "rel_error_nominal": None,
    }

    main_track = select_main_track(rows)
    if not main_track:
        return empty_result

    enriched = add_distance(
        main_track,
        focal_px=f_px,
        class_widths=class_widths,
        box_sigma_px=sigma_w,
        width_override_m=meas_w,
    )
    valid = [r for r in enriched if r["distance_m"] is not None]
    if not valid:
        return empty_result

    distances = np.array([float(r["distance_m"]) for r in valid], dtype=np.float64)
    box_widths = np.array([float(r["box_width_px"]) for r in valid], dtype=np.float64)
    widths_used = np.array([float(r["width_used_m"]) for r in valid], dtype=np.float64)

    median_dist = float(np.median(distances))
    mean_dist = float(np.mean(distances))
    std_dist = float(np.std(distances, ddof=1)) if len(distances) > 1 else 0.0
    bias_m = float(median_dist - d_true)
    rel_error = float(bias_m / d_true)
    median_box_w = float(np.median(box_widths))
    std_box_w = float(np.std(box_widths, ddof=1)) if len(box_widths) > 1 else 0.0
    effective_w = float(median_box_w * d_true / f_px)
    width_used = float(np.median(widths_used))
    pred_sigma = distance_sigma(d_true, sigma_w, width_used, f_px)

    median_dist_nominal: float | None = None
    rel_error_nominal: float | None = None
    if meas_w is not None:
        nominal_enriched = add_distance(
            main_track,
            focal_px=f_px,
            class_widths=class_widths,
            box_sigma_px=sigma_w,
            width_override_m=None,
        )
        nominal_dists = [
            float(r["distance_m"])
            for r in nominal_enriched
            if r["distance_m"] is not None
        ]
        if nominal_dists:
            median_dist_nominal = float(np.median(nominal_dists))
            rel_error_nominal = float((median_dist_nominal - d_true) / d_true)

    return {
        "detected": True,
        "n_frames": int(len(valid)),
        "median_distance_m": median_dist,
        "mean_distance_m": mean_dist,
        "std_distance_m": std_dist,
        "bias_m": bias_m,
        "rel_error": rel_error,
        "median_box_width_px": median_box_w,
        "std_box_width_px": std_box_w,
        "effective_width_m": effective_w,
        "width_used_m": width_used,
        "predicted_sigma_m": pred_sigma,
        "median_distance_nominal_m": median_dist_nominal,
        "rel_error_nominal": rel_error_nominal,
    }
