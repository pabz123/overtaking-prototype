# An Intelligent Advisory System for Human Drivers to Reduce Overtaking Road Accidents in Uganda

This repository holds the Python prototype for a standalone, monocular-camera overtaking risk advisory system targeting daytime Ugandan two-lane highways (Group 2, Bachelor of Computer Science, Mbarara University of Science and Technology). The prototype focuses on camera calibration, monocular distance estimation from bounding-box width, Kalman-filtered closing-speed estimation, and Tier 1 forward-visibility flags, using a pretrained detector and tracker as stand-ins during development.

Model used: YOLO26n via Ultralytics 8.4.264

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest -q
```
