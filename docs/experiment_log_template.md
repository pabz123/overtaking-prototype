# Field Experiment Log Template

Copy this template for every recording or field-test session (for example into `data/logs/YYYY-MM-DD_<experiment>.md`, kept outside Git under `data/`). Record measurements honestly as taken; never estimate missing values after the fact.

---

## 1. Session Metadata

- **Date:** `YYYY-MM-DD`
- **Start / end time (local):** `HH:MM – HH:MM`
- **Experiment ID(s):** `E1 / E2 / E3 / E4 / E5 / E6`
- **Location / road stretch:** `(e.g., quiet campus straight / Mbarara–Kabale km XX)`
- **Team members present & roles:**
  - Driver (never operates phone):
  - Passenger / camera & measurement operator:
  - Target vehicle driver (if applicable):

## 2. Phone & Camera Setup

- **Phone model & Android/OS version:**
- **Camera lens used:** `(e.g., main 1x rear lens; digital zoom locked at 1.0x)`
- **Video resolution & nominal FPS:** `(e.g., 1920x1080 @ 30 fps)`
- **Mount type:** `(windshield suction mount / dashboard mount / tripod)`
- **Mount height from ground (m):**
- **Camera pitch / tilt angle (deg) & how measured:**
- **Video stabilisation setting:** `(OFF / ON — note if phone does not allow disabling)`
- **Focus & exposure settings:** `(locked / auto)`
- **Camera calibration file used:** `(config/camera.yaml date, focal_px, RMS px)`

## 3. Environment & Road Conditions

- **Weather:** `(dry / overcast / bright sun / etc.)`
- **Lighting & sun direction:** `(front-lit / backlit / harsh glare / shadows)`
- **Road surface & lane markings:** `(flat / slight grade; clear / faded / absent markings)`
- **Safety measures:** `(off public highway / reflective vests / spotter / passenger operated)`

## 4. Target Vehicle & Width Measurement

- **Vehicle make, model & class:** `(car / minibus / bus / truck / motorcycle)`
- **Tape-measured width INCLUDING wing mirrors (m):**
- **Tape-measured body width excluding mirrors (m, optional):**
- **How measured & observer:** `(e.g., steel tape across outermost mirror edges)`

## 5. Ground-Truth Distance / Speed Measurements

- **Distance reference instrument:** `(30 m tape / measuring wheel / laser rangefinder)`
- **Reference endpoints used:** `(e.g., plumb point below phone lens to vehicle rear bumper)`
- **Speed reference instrument (for E3):** `(GNSS logger app name + logging Hz; vehicle speedometer cross-check)`
- **Speedometer / GNSS notes:** `(units, steady target speeds in km/h and m/s)`

## 6. Recorded Files & Clip Manifest

| `clip_id` | Video file | True distance (m) or speed (m/s) | Measured width (m) | Detector runs (`imgsz`) | Enriched CSV / Demo MP4 | Notes |
|---|---|---|---|---|---|---|
| | | | | | | |
| | | | | | | |

## 7. Problems Observed & Quality Checks

- **Timestamp check (`t_pos_msec/1000 - t_fps`):** `(steady < 0.04 s, or drifted / jumped?)`
- **Duplicate-timestamp warnings from `add_closing_speed`:** `(count, if any)`
- **Mount vibration, lens glare, focus hunting, or auto-stabilisation crop:**
- **Tracking issues (ID switches, lost tracks, wrong vehicle class, occlusions):**
- **Anything that requires repeating a clip:**
