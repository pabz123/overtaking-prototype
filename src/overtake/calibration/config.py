"""Camera configuration loading and focal-length resolution helpers."""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from overtake._validation import require_positive
from overtake.distance.width_distance import focal_length_px


def load_camera_config(path: str | Path) -> dict[str, Any]:
    """Load a camera configuration YAML file as a dictionary.

    Parameters
    ----------
    path : str or pathlib.Path
        Path to the YAML camera configuration file.

    Returns
    -------
    dict[str, Any]
        Parsed YAML mapping.

    Raises
    ------
    ValueError
        If the YAML document does not evaluate to a mapping (dict).
    """
    yaml_path = Path(path)
    loaded = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(
            f"Camera config at {yaml_path} must be a YAML mapping, "
            f"got {type(loaded).__name__}"
        )
    return dict(loaded)


def get_focal_px(config: Mapping[str, Any]) -> float:
    """Resolve the camera focal length in pixels from a camera configuration mapping.

    Returns ``config["focal_px"]`` if present and not ``None``. Otherwise computes
    the focal length from ``image_width_px`` and ``hfov_deg`` using
    :func:`overtake.distance.width_distance.focal_length_px` and emits a warning.

    Parameters
    ----------
    config : Mapping[str, Any]
        Camera configuration dictionary, typically loaded via
        :func:`load_camera_config`.

    Returns
    -------
    float
        Focal length in pixels.

    Raises
    ------
    ValueError
        If neither ``focal_px`` nor both ``image_width_px`` and ``hfov_deg``
        are provided, or if the supplied values are invalid.
    """
    focal_val = config.get("focal_px")
    if focal_val is not None:
        return require_positive(focal_val, "focal_px")

    image_width_px = config.get("image_width_px")
    hfov_deg = config.get("hfov_deg")
    if image_width_px is not None and hfov_deg is not None:
        warnings.warn(
            "focal_px not calibrated; using hfov_deg assumption",
            UserWarning,
            stacklevel=2,
        )
        return focal_length_px(image_width_px, hfov_deg)

    raise ValueError(
        "Camera config must provide 'focal_px' or both 'image_width_px' and 'hfov_deg'"
    )
