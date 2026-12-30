# An Intelligent Advisory System for Human Drivers to Reduce Overtaking Road Accidents in Uganda

Research prototype for a standalone, monocular-camera overtaking-risk advisory pipeline targeting daytime Ugandan two-lane highways (Group 2, Bachelor of Computer Science, Mbarara University of Science and Technology). This repository implements the Member 5 offline Python prototype: checkerboard camera calibration, monocular distance estimation from bounding-box width, Kalman-filtered closing-speed estimation, E2 distance evaluation, a synthetic range-feasibility simulation, and demo overlay video rendering. It is an experimental research tool and **not** a safety system.

Model used: YOLO26n via Ultralytics 8.4.264

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest -q                # full suite (includes slow YOLO26n tests if yolo26n.pt is present)
pytest -q -m "not slow"  # fast unit tests only (no model weights required)
```

**Licence note:** Ultralytics YOLO (`yolo26n.pt`) is distributed under **AGPL-3.0** (or a paid Enterprise licence). AGPL-3.0 is suitable for an open academic prototype, but any later closed-source or commercial distribution would require revisiting the licence or switching to a permissively licensed detector.

## Pipeline Commands

### 1. Camera Calibration (run once per phone and fixed video settings)

```bash
# Generate an exact-scale A4 landscape PDF (10x7 squares = 9x6 inner corners, 25 mm)
python scripts/make_checkerboard.py --out data/calib/checkerboard_10x7_25mm.pdf

# Extract every 15th frame from the calibration video
python scripts/extract_frames.py --video data/calib/board.mp4 --out-dir data/calib/frames --every 15

# Calibrate intrinsics (zero tangential distortion by default) and update config/camera.yaml
python scripts/calibrate_camera.py --images "data/calib/frames/*.jpg" --cols 9 --rows 6 --square-mm 25
```

### 2. One-Command Clip Pipeline (Detection -> Closing Speed -> Demo Video)

```bash
python scripts/run_pipeline.py \
  --video data/raw/clip.mp4 \
  --name clip_30m \
  --imgsz 640 \
  --width-m 1.85 \
  --true-closing-speed 11.1
```

Useful flags: `--dry-run` (print commands without running), `--no-demo` (skip demo `.mp4`), `--time-col t_pos_msec` (use OpenCV frame timestamps instead of `frame_idx / fps`), `--results-dir data/results`.

Output layout under `<results-dir>/` (default `data/results/`):
- `<name>__<imgsz>.csv` — raw tracked detections (format expected by `evaluate_distance.py`)
- `enriched/<name>__<imgsz>.csv` — detections with distance and closing-speed columns
- `plots/<name>__<imgsz>.png` — distance and closing-speed diagnostic plot
- `demo/<name>__<imgsz>.mp4` — video with green/orange uncertainty-gated box overlays

If a video player does not play the `mp4v` demo output and `ffmpeg` is installed, transcode to H.264:

```bash
ffmpeg -i data/results/demo/clip_30m__640.mp4 -vcodec libx264 data/results/demo/clip_30m__640_h264.mp4
```

### 3. Running Individual Stages

```bash
python scripts/run_detection.py --video data/raw/clip.mp4 --out data/results/clip_30m__640.csv --imgsz 640
python scripts/run_closing_speed.py --tracks data/results/clip_30m__640.csv --out data/results/enriched/clip_30m__640.csv --plot data/results/plots/clip_30m__640.png
python scripts/make_demo_video.py --video data/raw/clip.mp4 --enriched-csv data/results/enriched/clip_30m__640.csv --out data/results/demo/clip_30m__640.mp4
```

### 4. Static-Distance Field Evaluation (E2 / E4)

```bash
python scripts/evaluate_distance.py \
  --tracks-dir data/results \
  --clips data/ground_truth/clips.csv \
  --out data/results/e2_summary.csv \
  --plot data/results/e2_distance.png
```

### 5. Closing-Speed vs. Range Feasibility Simulation

```bash
python scripts/simulate_speed_vs_range.py \
  --out data/results/sim_speed_vs_range.png \
  --out-csv data/results/sim_speed_vs_range.csv
```

> **SIMULATION ONLY:** All tables and plots produced by `scripts/simulate_speed_vs_range.py` are **idealised synthetic simulations** generated from a pinhole model with i.i.d. Gaussian pixel noise. They are **not** field measurements and must always be labelled as `SIMULATION`.

## CSV Column Formats

- **Track CSV (`<results-dir>/<name>__<imgsz>.csv`):** `frame_idx`, `t_pos_msec`, `t_fps`, `track_id`, `class_name`, `conf`, `x1`, `y1`, `x2`, `y2`, `box_width_px`, `box_height_px`, `image_w`, `image_h`.
- **Enriched CSV (`<results-dir>/enriched/<name>__<imgsz>.csv`):** all Track CSV columns plus `width_used_m`, `distance_m`, `distance_sigma_m`, `kf_distance_m`, `kf_distance_sigma_m`, `closing_speed_mps`, `closing_speed_sigma_mps`, `closing_speed_ls_mps`, `kf_accepted`.
- **Ground-Truth Clips CSV (`data/ground_truth/clips.csv`):** `clip_id`, `true_distance_m`, `measured_width_m` (optional; blank falls back to nominal class width), `note`.
- **E2 Evaluation Summary CSV:** `clip_id`, `tag`, `true_distance_m`, `measured_width_m`, `detected`, `n_frames`, `median_distance_m`, `mean_distance_m`, `std_distance_m`, `bias_m`, `rel_error`, `median_box_width_px`, `std_box_width_px`, `effective_width_m`, `width_used_m`, `predicted_sigma_m`, `median_distance_nominal_m`, `rel_error_nominal`, `note`.

## Conventions

- **Closing speed (`m/s`):** positive means the vehicle ahead is **approaching** ($u = -dD/dt$); negative means receding.
- **Distances and vehicle widths:** metres (`m`).
- **Bounding-box coordinates and dimensions:** pixels (`px`) in the **original video frame**, regardless of `--imgsz`.
- **Timestamps:** `t_pos_msec` is in milliseconds (from OpenCV `CAP_PROP_POS_MSEC`) and `t_fps` is in seconds (`frame_idx / fps`).

## Assumptions and Known Limitations

- **Nominal vehicle width error:** `config/classes.yaml` assumes fixed widths (e.g., `car: 1.8 m`), while real cars vary roughly from 1.6 m to 2.0 m. A 10% width error produces roughly a 10% systematic error in both distance and closing speed at every range.
- **Pinhole model and uncertainty approximation:** distance uses $D = fW/w$ assuming a roughly head-on or rear-on view and fixed camera intrinsics (zoom and stabilisation off). The first-order uncertainty $\sigma_D = D^2 \sigma_w / (fW)$ becomes optimistic when boxes shrink to only a few pixels wide.
- **Constant-velocity Kalman filter:** assumes constant closing speed with white-noise acceleration (`q_accel = 1.0 m^2/s^3`) and independent per-frame pixel noise. Real detector jitter is temporally correlated, and accelerating or braking vehicles violate constant velocity.
- **Detection range at low input resolution:** downscaling 1080p frames to `640 px` shrinks distant vehicles to only a few pixels, degrading detection and ranging well before highway passing distances.
- **No field results yet:** all automated tests in `tests/` use synthetic data to verify implementation correctness. Real-road accuracy has not yet been measured; log every field session using [docs/experiment_log_template.md](docs/experiment_log_template.md).

## Planned Experiments

| ID | Experiment | Planned output | Status |
|---|---|---|---|
| E1 | Checkerboard camera calibration (video mode, fixed 1x lens) | `focal_px`, `cx`, `cy`, `dist_coeffs`, per-image & overall RMS error | not yet run |
| E2 | Static distance accuracy (measured targets across 10–60+ m) | Error vs. distance table & plot; measured vs. nominal width comparison; empirical `std_box_width_px` | not yet run |
| E3 | Closing speed vs. GNSS / speedometer reference | Raw vs. 10-frame LS vs. Kalman speed error & std plot | not yet run |
| E4 | Input downscaling comparison (`--imgsz 640` vs. `--imgsz 1280`) | Detection range and error comparison by tag | not yet run |
| E5 | Tier 1 visibility flag on curved, crest, and straight clips | Confusion matrix on recorded road clips | not yet run |
| E6 | End-to-end processing frame rate and latency on CPU / target phone | Mean inference ms/frame and effective FPS | not yet run |
