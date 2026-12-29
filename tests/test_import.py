import importlib


def test_import_overtake_and_subpackages() -> None:
    subpackages = [
        "overtake",
        "overtake.calibration",
        "overtake.detection",
        "overtake.tracking",
        "overtake.distance",
        "overtake.speed",
        "overtake.visibility",
        "overtake.decision",
        "overtake.evaluation",
        "overtake.videoio",
    ]
    for name in subpackages:
        module = importlib.import_module(name)
        assert module is not None
