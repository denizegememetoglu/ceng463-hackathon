"""Load phyphox exports into tidy pandas DataFrames.

Format facts (verified from the phyphox source code, see docs/phyphox-export-format.md):
- a CSV export is a zip with one CSV per export set plus a meta/ folder;
- the header is quoted, the separator is ',', ';' or tab, the decimal mark '.' or ',';
- every sensor has its own "Time (s)" column, so sensors must be merged by interpolation.

Shared data layout: data/raw/<subject>/<label>_<trial>.zip
(an extracted folder, a single .csv or an .xlsx with the same stem also works).
"""
from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .signal import resample

# phyphox name (lower case, unit removed) -> short column name.
# Names not listed here are kept as snake_case.
KNOWN_COLUMNS = {
    "time": "t",
    "acceleration x": "acc_x", "acceleration y": "acc_y", "acceleration z": "acc_z",
    "linear acceleration x": "lacc_x", "linear acceleration y": "lacc_y", "linear acceleration z": "lacc_z",
    "gyroscope x": "gyr_x", "gyroscope y": "gyr_y", "gyroscope z": "gyr_z",
    "magnetic field x": "mag_x", "magnetic field y": "mag_y", "magnetic field z": "mag_z",
    "pressure": "pressure",
    "illuminance": "illuminance",
}
SUPPORTED_SUFFIXES = (".zip", ".csv", ".xlsx")


def snake_case(text: str) -> str:
    """'Horizontal Accuracy' -> 'horizontal_accuracy' (used for unknown columns and set names)."""
    text = re.sub(r"[^0-9a-zA-Z]+", "_", text.strip().lower())
    return text.strip("_") or "col"


def normalise_columns(columns: list[str], set_name: str = "") -> list[str]:
    """Translate phyphox headers to short names (t, acc_x, gyr_abs, ...).

    The unit in brackets is dropped and matching is case-insensitive, because phyphox spells
    'Magnetic Field' and 'Magnetic field' differently in different experiments. The 'Gravity'
    set reuses the accelerometer headers, so the set name decides the prefix there.
    """
    gravity = set_name.strip().lower() == "gravity"
    names = []
    for col in columns:
        base = re.sub(r"\(.*?\)", "", str(col)).strip().lstrip("'").lower()
        name = KNOWN_COLUMNS.get(base, snake_case(base))
        if gravity and name.startswith("acc_"):
            name = "grav_" + name[4:]
        names.append(name)
    # 'Absolute ...' columns get the prefix of the x/y/z columns of the same file (acc_abs, gyr_abs ...)
    prefixes = [n.rsplit("_", 1)[0] for n in names if re.fullmatch(r"[a-z]+_[xyz]", n)]
    prefix = prefixes[0] if prefixes else "abs"
    names = [f"{prefix}_abs" if n.startswith("absolute") else n for n in names]
    # make duplicates unique instead of silently overwriting data
    seen: dict[str, int] = {}
    unique = []
    for n in names:
        seen[n] = seen.get(n, 0) + 1
        unique.append(n if seen[n] == 1 else f"{n}_{seen[n]}")
    return unique


def sensor_key(columns: list[str], set_name: str) -> str:
    """Dictionary key for one table: 'acc', 'gyr', ... if recognisable, else the snake_case set name."""
    for c in columns:
        if re.fullmatch(r"[a-z]+_[xyz]", c):
            return c.rsplit("_", 1)[0]
    others = [c for c in columns if c != "t"]
    if len(others) == 1:  # pressure, illuminance, ...
        return others[0]
    return snake_case(set_name)


def detect_dialect(text: str) -> tuple[str, str]:
    """Return (separator, decimal) of a phyphox CSV.

    The header is '"a"<sep>"b"', so the separator is whatever sits between closing and opening
    quotes. With ';' or tab as separator, a comma in the data can only be a decimal comma.
    """
    lines = text.splitlines()
    header = lines[0] if lines else ""
    sep = ","
    for candidate in (",", ";", "\t"):
        if f'"{candidate}"' in header:
            sep = candidate
            break
    data_line = lines[1] if len(lines) > 1 else ""
    decimal = "," if sep != "," and "," in data_line else "."
    return sep, decimal


def read_phyphox_csv(text: str, set_name: str = "") -> pd.DataFrame:
    """Parse one phyphox CSV text into a numeric DataFrame with normalised column names."""
    sep, decimal = detect_dialect(text)
    df = pd.read_csv(io.StringIO(text), sep=sep, decimal=decimal)
    return _tidy(df, set_name)


def _tidy(df: pd.DataFrame, set_name: str) -> pd.DataFrame:
    """Rename columns, force numbers, drop phyphox 'NaN' padding rows and sort by time."""
    df = df.copy()
    df.columns = normalise_columns(list(df.columns), set_name)
    df = df.apply(pd.to_numeric, errors="coerce")
    if "t" in df.columns:
        df = df.dropna(subset=["t"]).sort_values("t").reset_index(drop=True)
    return df


def _add(result: dict[str, pd.DataFrame], df: pd.DataFrame, set_name: str) -> None:
    key = sensor_key(list(df.columns), set_name)
    while key in result:  # two sets with the same key: keep both
        key += "_2"
    result[key] = df


def load_phyphox(path: str | Path) -> dict[str, pd.DataFrame]:
    """Load one phyphox recording: a .zip export, an extracted folder, a single .csv or an .xlsx.

    Returns {sensor_key: DataFrame}, e.g. {'acc': df(t, acc_x, acc_y, acc_z, acc_abs)}.
    The meta/ files are skipped (use read_meta for them).
    """
    path = Path(path)
    result: dict[str, pd.DataFrame] = {}
    if path.is_dir():
        for csv in sorted(path.rglob("*.csv")):
            if "meta" in csv.relative_to(path).parts[:-1]:
                continue
            _add(result, read_phyphox_csv(csv.read_text(encoding="utf-8"), csv.stem), csv.stem)
    elif path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as zf:
            for name in sorted(zf.namelist()):
                if not name.lower().endswith(".csv") or name.startswith("meta/") or "/meta/" in name:
                    continue
                stem = Path(name).stem
                _add(result, read_phyphox_csv(zf.read(name).decode("utf-8"), stem), stem)
    elif path.suffix.lower() == ".csv":
        _add(result, read_phyphox_csv(path.read_text(encoding="utf-8"), path.stem), path.stem)
    elif path.suffix.lower() == ".xlsx":
        sheets = pd.read_excel(path, sheet_name=None)  # needs openpyxl (installed, also in Colab)
        for name, df in sheets.items():
            if not name.startswith("Metadata"):
                _add(result, _tidy(df, name), name)
    else:
        raise ValueError(f"Unsupported phyphox file: {path} (use the CSV export; .xls is not supported)")
    if not result:
        raise ValueError(f"No sensor data found in {path}")
    return result


def read_meta(path: str | Path) -> dict[str, pd.DataFrame]:
    """Read meta/device.csv and meta/time.csv from a zip export or an extracted folder."""
    path = Path(path)
    out = {}
    for name in ("device", "time"):
        if path.is_dir() and (path / "meta" / f"{name}.csv").exists():
            text = (path / "meta" / f"{name}.csv").read_text(encoding="utf-8")
        elif path.suffix.lower() == ".zip":
            with zipfile.ZipFile(path) as zf:
                if f"meta/{name}.csv" not in zf.namelist():
                    continue
                text = zf.read(f"meta/{name}.csv").decode("utf-8")
        else:
            continue
        sep, decimal = detect_dialect(text)
        out[name] = pd.read_csv(io.StringIO(text), sep=sep, decimal=decimal)
    return out


def merge_sensors(dfs: dict[str, pd.DataFrame], rate_hz: float) -> pd.DataFrame:
    """Put all sensors of one recording on ONE uniform time grid by linear interpolation.

    Why: each sensor has its own irregular time stamps, but windowing and features need
    equally spaced samples shared by all channels. The grid only covers the time span where
    every sensor has data, so we never extrapolate.
    """
    starts = [df["t"].min() for df in dfs.values()]
    ends = [df["t"].max() for df in dfs.values()]
    t0, t1 = max(starts), min(ends)
    if not t1 > t0:
        raise ValueError("Sensors do not overlap in time")
    grid = np.arange(t0, t1 + 1e-9, 1.0 / rate_hz)
    merged = pd.DataFrame({"t": grid})
    for df in dfs.values():
        part = resample(df, rate_hz, grid=grid)
        for col in part.columns:
            if col != "t":
                merged[col] = part[col].to_numpy()
    return merged


def parse_recording_path(path: Path, root: Path) -> dict:
    """data/raw/<subject>/<label>_<trial>.zip -> {'subject', 'label', 'trial', 'recording_id'}.

    The trial is the part after the LAST underscore, so labels may contain underscores
    (e.g. jumping_jacks_2 -> label 'jumping_jacks', trial 2).
    """
    rel = path.relative_to(root)
    subject = rel.parts[0]
    stem = path.stem if path.is_file() else path.name
    label, _, trial = stem.rpartition("_")
    if not label:
        label, trial = stem, "1"
    trial_value: int | str = int(trial) if trial.isdigit() else trial
    return {"recording_id": f"{subject}/{stem}", "subject": subject, "label": label, "trial": trial_value}


def find_recordings(root: str | Path) -> list[Path]:
    """All recordings below root/<subject>/: files with a supported suffix or extracted folders."""
    root = Path(root)
    found = []
    for subject_dir in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")):
        for item in sorted(subject_dir.iterdir()):
            if item.name.startswith("."):
                continue
            if item.is_file() and item.suffix.lower() in SUPPORTED_SUFFIXES:
                found.append(item)
            elif item.is_dir() and any(item.rglob("*.csv")):
                found.append(item)
    return found


def load_recordings(root: str | Path, rate_hz: float = 50.0, sensors: list[str] | None = None) -> pd.DataFrame:
    """Load every recording below root into ONE long DataFrame.

    Each recording is merged/resampled to rate_hz and gets the columns recording_id, subject,
    label and trial. Keeping recording_id and subject on every row is what later lets us
    build windows that never cross recordings and use group-wise cross-validation.
    sensors: optional list of sensor keys to keep (e.g. ['acc', 'gyr']).
    """
    root = Path(root)
    frames = []
    for path in find_recordings(root):
        dfs = load_phyphox(path)
        if sensors is not None:
            dfs = {k: v for k, v in dfs.items() if k in sensors}
            if not dfs:
                continue
        df = merge_sensors(dfs, rate_hz)
        for key, value in parse_recording_path(path, root).items():
            df[key] = value
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"No recordings found below {root} (expected <subject>/<label>_<trial>.zip)")
    long = pd.concat(frames, ignore_index=True)
    meta = ["recording_id", "subject", "label", "trial", "t"]
    return long[meta + [c for c in long.columns if c not in meta]]
