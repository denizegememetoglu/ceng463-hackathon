"""Signal processing for sensor recordings: trim, resample, filter, windows, peaks.

Every function that works on a long DataFrame processes each recording separately
(group_col='recording_id'), so a filter or a window never mixes two recordings.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import butter, find_peaks, sosfiltfilt

META_COLS = ("recording_id", "subject", "label", "trial")


def signal_columns(df: pd.DataFrame) -> list[str]:
    """Numeric sensor columns: everything except time and the meta columns."""
    return [c for c in df.columns if c not in (*META_COLS, "t") and pd.api.types.is_numeric_dtype(df[c])]


def resample(df: pd.DataFrame, rate_hz: float, grid: np.ndarray | None = None) -> pd.DataFrame:
    """Linear interpolation of one recording onto a uniform time grid.

    Phone sensors deliver irregular time stamps; filters, FFTs and fixed-length windows
    assume equal spacing, so we interpolate first. NaNs are ignored per column.
    """
    if grid is None:
        grid = np.arange(df["t"].min(), df["t"].max() + 1e-9, 1.0 / rate_hz)
    out = pd.DataFrame({"t": grid})
    for col in signal_columns(df):
        ok = df["t"].notna() & df[col].notna()
        if not ok.any():  # column without a single value (e.g. GPS velocity before a fix)
            out[col] = np.nan
            continue
        out[col] = np.interp(grid, df.loc[ok, "t"].to_numpy(), df.loc[ok, col].to_numpy(dtype=float))
    return out


def trim(df: pd.DataFrame, start_s: float = 1.0, end_s: float = 1.0, group_col: str = "recording_id") -> pd.DataFrame:
    """Drop the first start_s and last end_s seconds of every recording.

    The edges contain pressing start/stop and putting the phone in the pocket, which is
    not the activity we want to learn.
    """
    def _trim(g: pd.DataFrame) -> pd.DataFrame:
        t0, t1 = g["t"].min(), g["t"].max()
        return g[(g["t"] >= t0 + start_s) & (g["t"] <= t1 - end_s)]

    if group_col not in df.columns:
        return _trim(df).reset_index(drop=True)
    return pd.concat([_trim(g) for _, g in df.groupby(group_col, sort=False)], ignore_index=True)


def butter_filter(x: np.ndarray, rate_hz: float, cutoff: float | tuple[float, float], kind: str = "low", order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth filter (kind = 'low', 'high' or 'band').

    sosfiltfilt runs the filter forwards and backwards (like filtfilt, but numerically more
    stable), so peaks are not shifted in time. cutoff is in Hz; for 'band' pass (low, high).
    """
    btype = {"low": "lowpass", "high": "highpass", "band": "bandpass"}[kind]
    if max(np.atleast_1d(cutoff)) >= rate_hz / 2:
        raise ValueError(f"cutoff {cutoff} Hz must be below the Nyquist frequency rate_hz/2 = {rate_hz / 2} Hz")
    sos = butter(order, cutoff, btype=btype, fs=rate_hz, output="sos")
    x = np.asarray(x, dtype=float)
    if len(x) <= 3 * (2 * len(sos) + 1):  # too short for filtfilt padding: return unchanged
        return x
    return sosfiltfilt(sos, x)


def filter_columns(df: pd.DataFrame, cols: list[str], rate_hz: float, cutoff, kind: str = "low",
                   order: int = 4, group_col: str = "recording_id") -> pd.DataFrame:
    """Apply butter_filter to some columns, recording by recording (no filtering across boundaries)."""
    df = df.copy()
    # row POSITIONS of each recording (positional numpy indexing is much faster than df.loc)
    groups = df.groupby(group_col, sort=False).indices if group_col in df.columns else {None: np.arange(len(df))}
    for col in cols:
        values = df[col].to_numpy(dtype=float, copy=True)
        for pos in groups.values():
            values[pos] = butter_filter(values[pos], rate_hz, cutoff, kind, order)
        df[col] = values
    return df


def separate_gravity(df: pd.DataFrame, rate_hz: float, cols=("acc_x", "acc_y", "acc_z"), cutoff: float = 0.3,
                     group_col: str = "recording_id") -> pd.DataFrame:
    """Split total acceleration into gravity (very slow part) and body acceleration (the rest).

    Gravity changes only when the phone rotates, so a low-pass at ~0.3 Hz estimates it
    (this is the approach of the UCI HAR dataset). Adds grav_lp_* and body_* columns.
    """
    low = filter_columns(df[[*([group_col] if group_col in df.columns else []), *cols]], list(cols),
                         rate_hz, cutoff, "low", group_col=group_col)
    df = df.copy()
    for col in cols:
        axis = col.split("_")[-1]
        df[f"grav_lp_{axis}"] = low[col].to_numpy()
        df[f"body_{axis}"] = df[col].to_numpy() - low[col].to_numpy()
    return df


def add_magnitude(df: pd.DataFrame, cols=("acc_x", "acc_y", "acc_z"), name: str | None = None) -> pd.DataFrame:
    """Euclidean norm sqrt(x^2+y^2+z^2): independent of how the phone is oriented in the pocket."""
    name = name or cols[0].rsplit("_", 1)[0] + "_mag"
    df = df.copy()
    df[name] = np.sqrt((df[list(cols)] ** 2).sum(axis=1))
    return df


def sliding_windows(df: pd.DataFrame, rate_hz: float, window_s: float = 2.56, overlap: float = 0.5,
                    group_col: str = "recording_id", drop_incomplete: bool = True) -> tuple[list[pd.DataFrame], pd.DataFrame]:
    """Cut every recording into fixed-length windows.

    Expects a uniform sampling rate (resample first). Windows are built per recording, so no
    window ever contains samples of two recordings. Returns (windows, meta): a list of window
    DataFrames and one meta row per window (window_id, recording_id, subject, label, trial,
    t_start, t_end, n_samples, complete). A shorter last window is dropped, or kept with
    complete=False when drop_incomplete=False.
    """
    size = int(round(window_s * rate_hz))
    step = max(1, int(round(size * (1 - overlap))))
    windows, rows = [], []
    meta_cols = [c for c in META_COLS if c in df.columns]
    for _, rec in df.groupby(group_col, sort=False):
        rec = rec.reset_index(drop=True)
        starts = list(range(0, len(rec) - size + 1, step))
        if not drop_incomplete and (not starts or starts[-1] + size < len(rec)):
            starts.append(starts[-1] + step if starts else 0)
        for s in starts:
            w = rec.iloc[s:s + size]
            if len(w) == 0:
                continue
            row = {"window_id": len(windows), **{c: w[c].iloc[0] for c in meta_cols},
                   "t_start": w["t"].iloc[0], "t_end": w["t"].iloc[-1], "n_samples": len(w),
                   "complete": len(w) == size}
            windows.append(w)
            rows.append(row)
    return windows, pd.DataFrame(rows)


def count_peaks(x: np.ndarray, rate_hz: float, min_interval_s: float = 0.3, prominence: float | None = None,
                height: float | None = None) -> np.ndarray:
    """Indices of peaks (steps, jumps, repetitions) using scipy.signal.find_peaks.

    min_interval_s: two events cannot be closer than this (e.g. 0.3 s for steps), which
    removes double-counting of one impact. prominence: how much a peak must stand out from
    its surroundings; default = 1 standard deviation of the signal.
    """
    x = np.asarray(x, dtype=float)
    if prominence is None:
        prominence = float(np.std(x))
    peaks, _ = find_peaks(x, distance=max(1, int(min_interval_s * rate_hz)), prominence=prominence, height=height)
    return peaks
