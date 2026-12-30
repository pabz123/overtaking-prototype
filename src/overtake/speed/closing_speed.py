"""Kalman-filtered and trailing least-squares closing-speed estimation.

Sign convention: closing speed ``u`` (in m/s) is POSITIVE when the vehicle
ahead is approaching (distance ``D`` is decreasing, so ``u = -dD/dt``).
"""

from __future__ import annotations

import warnings
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from overtake._validation import require_non_negative, require_positive
from overtake.distance.estimate import add_distance


class ClosingSpeedFilter:
    """Constant-velocity 1D Kalman filter estimating distance and closing speed.

    One instance should be maintained per tracked vehicle.

    State vector: ``x = [D, v]^T`` where ``D`` is distance in metres and
    ``v = dD/dt`` in m/s. Reported closing speed is ``u = -v`` (positive when
    the vehicle ahead gets closer).

    Parameters
    ----------
    q_accel : float, optional
        White-noise acceleration power spectral density in ``m^2 / s^3``
        (must be >= 0). Roughly, speed may drift by ``sqrt(q_accel)`` m/s
        each second. Defaults to 1.0.
    v_init_sigma_mps : float, optional
        Initial velocity standard deviation in m/s (> 0). Defaults to 20.0.
    gate_sigma : float, optional
        Mahalanobis innovation gate threshold in standard deviations (> 0).
        Measurements with ``y^2 / S > gate_sigma^2`` are rejected. Defaults to 4.0.
    max_rejects : int, optional
        Number of consecutive rejected measurements after which the filter
        re-initialises at the current measurement (must be >= 1). Defaults to 3.
    """

    def __init__(
        self,
        q_accel: float = 1.0,
        v_init_sigma_mps: float = 20.0,
        gate_sigma: float = 4.0,
        max_rejects: int = 3,
    ) -> None:
        self.q_accel = require_non_negative(q_accel, "q_accel")
        self.v_init_sigma_mps = require_positive(v_init_sigma_mps, "v_init_sigma_mps")
        self.gate_sigma = require_positive(gate_sigma, "gate_sigma")
        max_rej = int(max_rejects)
        if max_rej < 1:
            raise ValueError(f"max_rejects must be at least 1, got {max_rejects!r}")
        self.max_rejects = max_rej

        self._x: np.ndarray | None = None
        self._P: np.ndarray | None = None
        self._t_prev: float | None = None
        self._reject_count: int = 0

    def _initialise(self, t_s: float, distance_m: float, distance_sigma_m: float) -> None:
        """Initialise or re-initialise filter state and covariance at a measurement."""
        self._x = np.array([distance_m, 0.0], dtype=np.float64)
        self._P = np.diag([distance_sigma_m ** 2, self.v_init_sigma_mps ** 2]).astype(
            np.float64
        )
        self._t_prev = t_s
        self._reject_count = 0

    def _format_output(self, accepted: bool) -> dict[str, Any]:
        """Package current filter state and uncertainties into the output dict."""
        assert self._x is not None and self._P is not None
        return {
            "distance_m": float(self._x[0]),
            "distance_sigma_m": float(np.sqrt(max(0.0, float(self._P[0, 0])))),
            "closing_speed_mps": float(-self._x[1]),
            "closing_speed_sigma_mps": float(np.sqrt(max(0.0, float(self._P[1, 1])))),
            "accepted": bool(accepted),
        }

    def update(
        self,
        t_s: float,
        distance_m: float,
        distance_sigma_m: float,
    ) -> dict[str, Any]:
        """Predict to ``t_s`` and assimilate a distance measurement with gating.

        Parameters
        ----------
        t_s : float
            Measurement timestamp in seconds (must be strictly greater than the
            previous timestamp after the first call).
        distance_m : float
            Measured distance to the vehicle in metres (> 0).
        distance_sigma_m : float
            One-sigma uncertainty of ``distance_m`` in metres (> 0).

        Returns
        -------
        dict[str, Any]
            Dictionary with keys ``distance_m`` (m), ``distance_sigma_m`` (m),
            ``closing_speed_mps`` (m/s, positive = approaching),
            ``closing_speed_sigma_mps`` (m/s), and ``accepted`` (bool).
            When a measurement fails the innovation gate, the update is skipped
            (``accepted=False``) and the state stays at the predicted values;
            once ``max_rejects`` consecutive rejections occur, the filter
            re-initialises at the current measurement (returning the reset
            state with ``accepted=False`` to flag the gated reset).

        Raises
        ------
        ValueError
            If ``t_s`` is non-finite, ``dt = t_s - t_prev <= 0`` on subsequent
            calls, or ``distance_m`` / ``distance_sigma_m`` is non-positive.
        """
        t_val = float(t_s)
        if not np.isfinite(t_val):
            raise ValueError(f"t_s must be finite, got {t_s!r}")
        d_val = require_positive(distance_m, "distance_m")
        sig_d = require_positive(distance_sigma_m, "distance_sigma_m")

        if self._x is None or self._P is None or self._t_prev is None:
            self._initialise(t_val, d_val, sig_d)
            return self._format_output(accepted=True)

        dt = t_val - self._t_prev
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError(
                f"Timestamps must be strictly increasing (dt > 0), got dt={dt!r} "
                f"(t_s={t_val!r}, t_prev={self._t_prev!r})"
            )

        # Constant-velocity prediction step
        F = np.array([[1.0, dt], [0.0, 1.0]], dtype=np.float64)
        Q = self.q_accel * np.array(
            [
                [(dt ** 3) / 3.0, (dt ** 2) / 2.0],
                [(dt ** 2) / 2.0, dt],
            ],
            dtype=np.float64,
        )
        x_pred = F @ self._x
        P_pred = F @ self._P @ F.T + Q

        # Scalar measurement H = [1, 0], R = sigma_D^2
        R = sig_d ** 2
        y = d_val - float(x_pred[0])
        S = float(P_pred[0, 0]) + R

        if (y ** 2) / S > self.gate_sigma ** 2:
            self._reject_count += 1
            if self._reject_count >= self.max_rejects:
                self._initialise(t_val, d_val, sig_d)
            else:
                self._x = x_pred
                self._P = P_pred
                self._t_prev = t_val
            return self._format_output(accepted=False)

        # Accepted measurement: Joseph-form covariance update
        self._reject_count = 0
        K = P_pred[:, 0] / S
        x_upd = x_pred + K * y
        I_KH = np.eye(2, dtype=np.float64) - np.outer(
            K, np.array([1.0, 0.0], dtype=np.float64)
        )
        P_upd = I_KH @ P_pred @ I_KH.T + R * np.outer(K, K)

        self._x = x_upd
        self._P = P_upd
        self._t_prev = t_val
        return self._format_output(accepted=True)


def ls_closing_speed(
    times_s: Sequence[float] | np.ndarray,
    distances_m: Sequence[float] | np.ndarray,
    window: int = 10,
) -> np.ndarray:
    """Compute trailing ordinary least-squares closing speed over ``window`` samples.

    Fits a straight line to ``distances_m`` against the actual timestamps
    ``times_s`` (without assuming uniform frame spacing) over each trailing
    window of ``window`` samples, and returns ``u = -slope`` (positive when
    approaching).

    Parameters
    ----------
    times_s : Sequence[float] or numpy.ndarray
        1D sequence of timestamps in seconds.
    distances_m : Sequence[float] or numpy.ndarray
        1D sequence of distances in metres, same length as ``times_s``.
    window : int, optional
        Number of samples per trailing window (must be >= 2). Defaults to 10.

    Returns
    -------
    numpy.ndarray
        1D ``float64`` array of closing speeds in m/s (positive = approaching),
        with ``NaN`` for the first ``window - 1`` entries (or any window with
        non-finite inputs or zero time span).

    Raises
    ------
    ValueError
        If ``window < 2``, inputs are not 1D, or ``times_s`` and ``distances_m``
        differ in length.
    """
    win = int(window)
    if win < 2:
        raise ValueError(f"window must be at least 2, got {window!r}")

    t_arr = np.asarray(times_s, dtype=np.float64)
    d_arr = np.asarray(distances_m, dtype=np.float64)
    if t_arr.ndim != 1 or d_arr.ndim != 1 or t_arr.shape != d_arr.shape:
        raise ValueError(
            f"times_s and distances_m must be 1D arrays of equal length, "
            f"got shapes {t_arr.shape} and {d_arr.shape}"
        )

    n = len(t_arr)
    out = np.full(n, np.nan, dtype=np.float64)
    for i in range(win - 1, n):
        t_win = t_arr[i - win + 1 : i + 1]
        d_win = d_arr[i - win + 1 : i + 1]
        if not (np.all(np.isfinite(t_win)) and np.all(np.isfinite(d_win))):
            continue
        dt = t_win - float(np.mean(t_win))
        denom = float(np.dot(dt, dt))
        if denom <= 0.0:
            continue
        dd = d_win - float(np.mean(d_win))
        slope = float(np.dot(dt, dd) / denom)
        out[i] = -slope
    return out


def _time_to_seconds(value: Any, time_col: str) -> float:
    """Convert a timestamp column value to seconds."""
    val = float(value)
    if time_col == "t_pos_msec" or time_col.endswith("_msec"):
        return val / 1000.0
    return val


def add_closing_speed(
    rows: Sequence[Mapping[str, Any]],
    focal_px: float,
    class_widths: Mapping[str, float],
    box_sigma_px: float = 1.0,
    width_override_m: float | None = None,
    time_col: str = "t_fps",
    q_accel: float = 1.0,
    window: int = 10,
) -> list[dict[str, Any]]:
    """Augment track-table rows with monocular distances and closing-speed estimates.

    Calls :func:`overtake.distance.estimate.add_distance` first, then processes
    each ``track_id`` independently in ascending ``time_col`` order using a
    :class:`ClosingSpeedFilter` and :func:`ls_closing_speed`. Never mutates the
    input rows. Rows with ``track_id is None`` or missing ``distance_m``
    receive ``None`` for all closing-speed keys.

    Parameters
    ----------
    rows : Sequence[Mapping[str, Any]]
        Track table rows (e.g. from :func:`overtake.tracking.track_table.read_csv`).
    focal_px : float
        Camera focal length in pixels (> 0).
    class_widths : Mapping[str, float]
        Mapping of class names to nominal widths in metres.
    box_sigma_px : float, optional
        Bounding-box width uncertainty in pixels (> 0). Defaults to 1.0.
    width_override_m : float or None, optional
        Optional measured vehicle width in metres overriding ``class_widths``.
    time_col : str, optional
        Timestamp column name: ``"t_fps"`` (seconds) or ``"t_pos_msec"``
        (milliseconds, automatically converted to seconds). Defaults to ``"t_fps"``.
    q_accel : float, optional
        Kalman acceleration process-noise PSD in ``m^2 / s^3``. Defaults to 1.0.
    window : int, optional
        Trailing window length (frames) for least-squares closing speed. Defaults to 10.

    Returns
    -------
    list[dict[str, Any]]
        New list of new dicts in the original row order, augmented with
        ``width_used_m``, ``distance_m``, ``distance_sigma_m``,
        ``kf_distance_m``, ``kf_distance_sigma_m``, ``closing_speed_mps``,
        ``closing_speed_sigma_mps``, ``closing_speed_ls_mps``, and
        ``kf_accepted``.
    """
    enriched = add_distance(
        rows=rows,
        focal_px=focal_px,
        class_widths=class_widths,
        box_sigma_px=box_sigma_px,
        width_override_m=width_override_m,
    )

    kf_keys = (
        "kf_distance_m",
        "kf_distance_sigma_m",
        "closing_speed_mps",
        "closing_speed_sigma_mps",
        "closing_speed_ls_mps",
        "kf_accepted",
    )
    for row in enriched:
        for key in kf_keys:
            row[key] = None

    by_track: dict[Any, list[int]] = defaultdict(list)
    for idx, row in enumerate(enriched):
        tid = row.get("track_id")
        if tid is None or row.get("distance_m") is None or row.get("distance_sigma_m") is None:
            continue
        raw_t = row.get(time_col)
        if raw_t is None or not np.isfinite(float(raw_t)):
            continue
        by_track[tid].append(idx)

    skipped_non_increasing = 0
    for indices in by_track.values():
        sorted_indices = sorted(
            indices,
            key=lambda i: (_time_to_seconds(enriched[i][time_col], time_col), i),
        )
        valid_indices: list[int] = []
        valid_times_s: list[float] = []
        last_time_s: float | None = None
        for idx in sorted_indices:
            t_s = _time_to_seconds(enriched[idx][time_col], time_col)
            if last_time_s is not None and t_s <= last_time_s:
                skipped_non_increasing += 1
                continue
            valid_indices.append(idx)
            valid_times_s.append(t_s)
            last_time_s = t_s

        if not valid_indices:
            continue

        dists_m = [float(enriched[i]["distance_m"]) for i in valid_indices]
        ls_speeds = ls_closing_speed(valid_times_s, dists_m, window=window)

        kf = ClosingSpeedFilter(q_accel=q_accel)
        for pos, idx in enumerate(valid_indices):
            row = enriched[idx]
            kf_out = kf.update(
                t_s=valid_times_s[pos],
                distance_m=dists_m[pos],
                distance_sigma_m=float(row["distance_sigma_m"]),
            )
            ls_val = float(ls_speeds[pos])
            row["kf_distance_m"] = kf_out["distance_m"]
            row["kf_distance_sigma_m"] = kf_out["distance_sigma_m"]
            row["closing_speed_mps"] = kf_out["closing_speed_mps"]
            row["closing_speed_sigma_mps"] = kf_out["closing_speed_sigma_mps"]
            row["closing_speed_ls_mps"] = None if np.isnan(ls_val) else ls_val
            row["kf_accepted"] = kf_out["accepted"]

    if skipped_non_increasing > 0:
        warnings.warn(
            f"Skipped {skipped_non_increasing} row(s) with non-increasing timestamps "
            f"in '{time_col}'.",
            UserWarning,
            stacklevel=2,
        )

    return enriched
