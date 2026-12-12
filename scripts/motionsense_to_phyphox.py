"""Convert the MotionSense DeviceMotion data into the shared phyphox layout (for Mock A / dry runs).

Source: https://github.com/mmalekzadeh/motion-sense (MIT license), file data/A_DeviceMotion_data.zip
(iPhone 6s in the front trouser pocket, 24 subjects, 50 Hz, columns attitude.*, gravity.*,
rotationRate.*, userAcceleration.*; accelerations in g, rotation rate in rad/s).

Output: <out>/<subject>/<label>_<trial>.zip, one phyphox-style CSV export per trial with
  Accelerometer.csv        total acceleration incl. gravity = -(gravity + userAcceleration) * 9.81
  Linear Acceleration.csv  -userAcceleration * 9.81
  Gyroscope.csv            rotationRate (rad/s)
  meta/device.csv, meta/time.csv
and <out>/subjects_info.csv (subject, weight, height, age, gender).

Choices (say them when asked):
- Core Motion reports acceleration in g with the opposite sign to Android, where a phone lying
  face up reads about +9.81 m/s^2 on z (as in the real Android phyphox exports we tested).
  Multiplying by -9.81 gives the units and sign of phyphox's "Acceleration with g".
- The source has no time stamps, only a 50 Hz sample index, so t = index / 50. Real phyphox
  exports are irregular and faster (100-500 Hz); the pipeline resamples to 50 Hz anyway.
- subject = 's' + two-digit code, label = activity name, trial = the MotionSense trial code,
  so every (subject, label, trial) is unique and the group-wise split works as with own data.

Usage: uv run python scripts/motionsense_to_phyphox.py --zip data/external/motionsense/A_DeviceMotion_data.zip
"""
from __future__ import annotations

import argparse
import io
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

G = 9.81
LABELS = {"dws": "downstairs", "ups": "upstairs", "wlk": "walk", "jog": "jog", "sit": "sit", "std": "stand"}
SETS = {
    "Accelerometer": ["Time (s)", "Acceleration x (m/s^2)", "Acceleration y (m/s^2)", "Acceleration z (m/s^2)"],
    "Linear Acceleration": ["Time (s)", "Linear Acceleration x (m/s^2)", "Linear Acceleration y (m/s^2)",
                            "Linear Acceleration z (m/s^2)"],
    "Gyroscope": ["Time (s)", "Gyroscope x (rad/s)", "Gyroscope y (rad/s)", "Gyroscope z (rad/s)"],
}
PATTERN = re.compile(r"^A_DeviceMotion_data/([a-z]{3})_(\d+)/sub_(\d+)\.csv$")


def phyphox_csv(columns: list[str], data: np.ndarray) -> str:
    """Comma CSV with quoted header and Android-style numbers (1.234567890E-2), vectorised."""
    buf = io.StringIO()
    np.savetxt(buf, data, fmt="%.9E", delimiter=",")
    body = re.sub(r"E([+-])0*(\d)", lambda m: "E" + ("-" if m.group(1) == "-" else "") + m.group(2), buf.getvalue())
    return ",".join(f'"{c}"' for c in columns) + "\n" + body


def meta_files(trial_name: str) -> dict[str, str]:
    device = [("version", "converted"), ("deviceModel", "iPhone 6s (MotionSense)"), ("deviceBaseOS", "iOS"),
              ("source", f"MotionSense A_DeviceMotion_data/{trial_name}")]
    dev = '"property","value"\n' + "".join(f'"{k}","{v}"\n' for k, v in device)
    time = '"event","experiment time","system time","system time text"\n"START",0.000000000E0,0.000,"unknown"\n'
    return {"meta/device.csv": dev, "meta/time.csv": time}


def convert_one(raw: pd.DataFrame, rate_hz: float = 50.0) -> dict[str, np.ndarray]:
    t = np.arange(len(raw)) / rate_hz
    grav = raw[["gravity.x", "gravity.y", "gravity.z"]].to_numpy()
    user = raw[["userAcceleration.x", "userAcceleration.y", "userAcceleration.z"]].to_numpy()
    rot = raw[["rotationRate.x", "rotationRate.y", "rotationRate.z"]].to_numpy()
    return {
        "Accelerometer": np.column_stack([t, -(grav + user) * G]),
        "Linear Acceleration": np.column_stack([t, -user * G]),
        "Gyroscope": np.column_stack([t, rot]),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--zip", type=Path, default=Path("data/external/motionsense/A_DeviceMotion_data.zip"))
    ap.add_argument("--subjects-info", type=Path, default=Path("data/external/motionsense/data_subjects_info.csv"))
    ap.add_argument("--out", type=Path, default=Path("data/external/mock"))
    ap.add_argument("--overwrite", action="store_true", help="replace existing zips")
    args = ap.parse_args(argv)

    n = 0
    with zipfile.ZipFile(args.zip) as src:
        for name in sorted(src.namelist()):
            m = PATTERN.match(name)  # skips folders and the __MACOSX/ resource-fork copies
            if not m:
                continue
            code, trial, sub = m.group(1), int(m.group(2)), int(m.group(3))
            out = args.out / f"s{sub:02d}" / f"{LABELS[code]}_{trial}.zip"
            if out.exists() and not args.overwrite:
                continue
            raw = pd.read_csv(io.BytesIO(src.read(name)), index_col=0)
            out.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
                for set_name, data in convert_one(raw).items():
                    zf.writestr(f"{set_name}.csv", phyphox_csv(SETS[set_name], data))
                for meta_name, text in meta_files(f"{code}_{trial}/sub_{sub}.csv").items():
                    zf.writestr(meta_name, text)
            n += 1
    if args.subjects_info.exists():
        info = pd.read_csv(args.subjects_info, encoding="utf-8-sig")
        info.insert(0, "subject", [f"s{int(c):02d}" for c in info["code"]])
        info.to_csv(args.out / "subjects_info.csv", index=False)
    print(f"wrote {n} recordings to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
