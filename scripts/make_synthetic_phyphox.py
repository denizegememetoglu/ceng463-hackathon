"""Generate synthetic phyphox recordings in the verified export format (fully offline).

Layout (shared data convention): <out>/<subject>/<label>_<trial>.zip
Each zip imitates a multi-sensor "simple experiment" export made with phyphox on Android:
  Accelerometer.csv  ("Time (s)", "Acceleration x (m/s^2)", ...)   -- includes gravity
  Gyroscope.csv      ("Time (s)", "Gyroscope x (rad/s)", ...)
  meta/device.csv, meta/time.csv
Numbers use the Android pattern 0.000000000E0, every sensor has its own irregular time stamps.

Subjects differ in cadence, amplitude, phone orientation and noise, so a model can partly
"recognise the person" -- which is exactly what makes random K-fold CV look too good.
Also writes <out>/ground_truth.csv with the true number of steps/jumps per recording.

Usage: uv run python scripts/make_synthetic_phyphox.py [--out data/synthetic] [--subjects 5] [--trials 2]
"""
from __future__ import annotations

import argparse
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

G = 9.81
ACTIVITIES = ("sit", "stand", "walk", "run", "jump")
HEADERS = {
    "Accelerometer": ["Time (s)", "Acceleration x (m/s^2)", "Acceleration y (m/s^2)", "Acceleration z (m/s^2)"],
    "Gyroscope": ["Time (s)", "Gyroscope x (rad/s)", "Gyroscope y (rad/s)", "Gyroscope z (rad/s)"],
}


# ---------------------------------------------------------------- phyphox file writing
def fmt_number(v: float, decimal: str = ".") -> str:
    """Java DecimalFormat('0.000000000E0') style: 1.234567890E-2 (no '+', no exponent padding)."""
    if not np.isfinite(v):
        return "NaN"
    mantissa, exp = f"{v:.9E}".split("E")
    return f"{mantissa}E{int(exp)}".replace(".", decimal)


def to_phyphox_csv(columns: list[str], data: np.ndarray, sep: str = ",", decimal: str = ".") -> str:
    """One export set as phyphox writes it: quoted header, separator, padded NaN cells."""
    lines = [sep.join(f'"{c}"' for c in columns)]
    for row in data:
        lines.append(sep.join(fmt_number(v, decimal) for v in row))
    return "\n".join(lines) + "\n"


def meta_files(sep: str = ",", decimal: str = ".", start_unix: float = 1765530000.0) -> dict[str, str]:
    """meta/device.csv and meta/time.csv with the verified headers (values are illustrative)."""
    device = [("version", "1.2.1"), ("build", "1020100"), ("fileFormat", "1.19"), ("deviceModel", "Synthetic"),
              ("deviceBrand", "hackkit"), ("deviceManufacturer", "hackkit"), ("deviceBaseOS", "Android"),
              ("deviceRelease", "15")]
    dev = [sep.join(['"property"', '"value"'])] + [sep.join([f'"{k}"', f'"{v}"']) for k, v in device]
    time = [sep.join(['"event"', '"experiment time"', '"system time"', '"system time text"']),
            sep.join(['"START"', fmt_number(0.0, decimal), f"{start_unix:.3f}".replace(".", decimal),
                      '"2026-12-12 10:00:00.000 UTC+03:00"'])]
    return {"meta/device.csv": "\n".join(dev) + "\n", "meta/time.csv": "\n".join(time) + "\n"}


def write_zip(path: Path, sets: dict[str, tuple[list[str], np.ndarray]], sep: str = ",", decimal: str = ".") -> None:
    """Write a full phyphox CSV export zip: <set>.csv per set + meta/ folder."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, (cols, data) in sets.items():
            zf.writestr(f"{name}.csv", to_phyphox_csv(cols, data, sep, decimal))
        for name, text in meta_files(sep, decimal).items():
            zf.writestr(name, text)


# ---------------------------------------------------------------- signal synthesis
def rotation_matrix(rng: np.random.Generator, max_angle_deg: float) -> np.ndarray:
    """Random rotation (Rodrigues formula): how the phone sits in the pocket."""
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    a = np.deg2rad(rng.uniform(-max_angle_deg, max_angle_deg))
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * k @ k


def irregular_times(rng: np.random.Generator, duration: float, rate_hz: float) -> np.ndarray:
    """Slightly irregular time stamps like a phone OS delivers them."""
    dt = (1.0 / rate_hz) * (1 + 0.08 * rng.standard_normal(int(duration * rate_hz * 1.2)))
    t = np.cumsum(np.clip(dt, 0.2 / rate_hz, None)) + rng.uniform(0, 1.0 / rate_hz)
    return t[t < duration]


def pulse_train(t: np.ndarray, events: np.ndarray, width: float, amplitude: float) -> np.ndarray:
    """Sum of Gaussian bumps at the event times (one bump per step / jump landing)."""
    out = np.zeros_like(t)
    for e in events:
        out += amplitude * np.exp(-0.5 * ((t - e) / width) ** 2)
    return out


def body_motion(label: str, t: np.ndarray, subj: dict, rng: np.random.Generator, active: tuple[float, float]):
    """World-frame body acceleration (m/s^2, z = up), rotation rate (rad/s) and the event times.

    active = (start, end) of the real activity; outside it the person just stands/handles the phone.
    """
    acc = np.zeros((len(t), 3))
    gyr = np.zeros((len(t), 3))
    events = np.array([])
    t0, t1 = active
    if label in ("walk", "run"):
        cadence = subj["cadence"] * (1.0 if label == "walk" else 1.35)  # steps per second
        amp = subj["amp"] * (2.5 if label == "walk" else 5.0)
        n = int((t1 - t0) * cadence)
        events = t0 + (np.arange(n) + 0.5) / cadence + rng.normal(0, 0.015, n)
        events = events[(events > t0) & (events < t1)]
        acc[:, 2] = pulse_train(t, events, 0.06, amp) - pulse_train(t, events + 0.5 / cadence, 0.1, 0.4 * amp)
        stride = 2 * np.pi * cadence / 2 * (t - t0)
        on = (t > t0) & (t < t1)
        acc[:, 0] = on * 0.35 * amp * np.sin(2 * stride)
        acc[:, 1] = on * 0.2 * amp * np.sin(stride)
        gyr[:, 0] = on * subj["amp"] * (0.8 if label == "walk" else 2.0) * np.sin(stride)
        gyr[:, 2] = on * subj["amp"] * 0.3 * np.sin(stride + 1.0)
    elif label == "jump":
        rate = subj["jump_rate"]
        n = int((t1 - t0) * rate)
        events = t0 + (np.arange(n) + 0.7) / rate + rng.normal(0, 0.03, n)
        events = events[(events > t0) & (events < t1)]
        flight = 0.35
        for e in events:  # free fall during flight (cancels gravity), then a landing impact
            acc[(t > e - flight) & (t < e), 2] -= G * 0.9
        acc[:, 2] += pulse_train(t, events, 0.04, 22.0 * subj["amp"])
        gyr[:, 1] = pulse_train(t, events, 0.05, 1.2 * subj["amp"])
    elif label == "stand":
        acc[:, 0] = 0.15 * np.sin(2 * np.pi * 0.25 * t + rng.uniform(0, 6))  # slow body sway
        gyr[:, 0] = 0.03 * np.sin(2 * np.pi * 0.25 * t)
    # sit: no movement, only noise
    handling = (t < t0) | (t > t1)  # picking up / pocketing the phone at the edges
    acc[handling] += rng.normal(0, 1.5, (handling.sum(), 3))
    gyr[handling] += rng.normal(0, 0.6, (handling.sum(), 3))
    return acc, gyr, events


def make_recording(label: str, subj: dict, rng: np.random.Generator, duration: float = 20.0,
                   rate_acc: float = 100.0, rate_gyr: float = 100.0, edge_s: float = 1.5):
    """Return {set name: (columns, data)} and the true event count for one recording."""
    active = (edge_s, duration - edge_s)
    t_acc = irregular_times(rng, duration, rate_acc)
    t_gyr = irregular_times(rng, duration, rate_gyr)
    # posture: thigh horizontal when sitting (gravity mostly along the phone's z), vertical otherwise
    posture = rotation_matrix(rng, 10) @ (subj["sit_R"] if label == "sit" else subj["stand_R"])
    world_to_phone = posture.T
    acc_w, gyr_w, events = body_motion(label, t_acc, subj, rng, active)
    gravity = np.array([0.0, 0.0, G])
    acc = (acc_w + gravity) @ world_to_phone.T + rng.normal(0, subj["noise"], acc_w.shape)
    _, gyr_w2, _ = body_motion(label, t_gyr, subj, np.random.default_rng(int(rng.integers(1e9))), active)
    gyr = gyr_w2 @ world_to_phone.T + rng.normal(0, subj["noise"] * 0.05, gyr_w2.shape)
    sets = {
        "Accelerometer": (HEADERS["Accelerometer"], np.column_stack([t_acc, acc])),
        "Gyroscope": (HEADERS["Gyroscope"], np.column_stack([t_gyr, gyr])),
    }
    return sets, len(events)


def make_subject(rng: np.random.Generator, placement: str) -> dict:
    """Person-specific parameters: the source of between-subject variability.

    placement 'thigh' (trouser pocket): sitting turns the phone by ~90 degrees, easy to see.
    placement 'chest' (jacket pocket): sitting only leans the phone a little, so sit and
    stand look alike -- a realistic source of confusion for error analysis.
    """
    pocket = rotation_matrix(rng, 50)  # how this person's phone sits in the pocket
    upright = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=float)  # y axis points up
    stand_R = pocket @ upright
    sit_R = pocket if placement == "thigh" else pocket @ rotation_matrix(rng, 20) @ upright
    return {"cadence": rng.uniform(1.4, 2.1), "amp": rng.uniform(0.5, 1.6), "jump_rate": rng.uniform(0.8, 1.5),
            "noise": rng.uniform(0.1, 0.5), "placement": placement, "stand_R": stand_R, "sit_R": sit_R}


def generate(out: Path, n_subjects: int = 5, n_trials: int = 2, duration: float = 20.0, seed: int = 0) -> pd.DataFrame:
    """Write all recordings and ground_truth.csv; returns the ground-truth table."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(1, n_subjects + 1):
        subj = make_subject(rng, "chest" if s % 2 == 0 else "thigh")
        for label in ACTIVITIES:
            for trial in range(1, n_trials + 1):
                sets, n_events = make_recording(label, subj, rng, duration)
                write_zip(out / f"s{s}" / f"{label}_{trial}.zip", sets)
                rows.append({"recording_id": f"s{s}/{label}_{trial}", "subject": f"s{s}", "label": label,
                             "trial": trial, "placement": subj["placement"], "n_events": n_events})
    truth = pd.DataFrame(rows)
    truth.to_csv(out / "ground_truth.csv", index=False)
    return truth


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", default="data/synthetic")
    p.add_argument("--subjects", type=int, default=5)
    p.add_argument("--trials", type=int, default=2)
    p.add_argument("--duration", type=float, default=20.0)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    truth = generate(Path(a.out), a.subjects, a.trials, a.duration, a.seed)
    print(f"wrote {len(truth)} recordings to {a.out}")


if __name__ == "__main__":
    main()
