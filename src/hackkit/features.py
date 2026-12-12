"""Hand-crafted features per window and channel (classic smartphone-HAR features).

extract_features(windows, meta, rate_hz) returns one row per window: the meta columns
(window_id, recording_id, subject, label, ...) followed by '<channel>_<feature>' columns.
FEATURE_DESCRIPTIONS says in one line what each feature captures physically.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import find_peaks, welch

from .signal import signal_columns

FEATURE_DESCRIPTIONS = {
    "mean": "average level; for raw acceleration mostly the gravity share on this axis (= phone orientation)",
    "std": "how strongly the signal varies around its mean (movement intensity)",
    "min": "lowest value (e.g. near free fall during a jump)",
    "max": "highest value (e.g. landing impact)",
    "range": "max - min, peak-to-peak amplitude of the movement",
    "median": "typical level, robust to spikes",
    "iqr": "spread of the middle 50% of values, robust to spikes",
    "mad": "median absolute deviation from the median, robust intensity measure",
    "rms": "root mean square, overall signal magnitude including the mean",
    "energy": "mean of squared values (rms^2), the average power of the signal",
    "skew": "asymmetry: short strong peaks in one direction (impacts) give large |skew|",
    "kurtosis": "peakedness: rare large spikes give high kurtosis",
    "zcr": "zero-crossing rate per second, a crude frequency estimate (meaningful for gravity-free signals)",
    "mcr": "mean-crossing rate per second, crude frequency estimate that ignores the offset",
    "n_peaks": "number of prominent peaks per second (steps, jumps, repetitions)",
    "autocorr": "autocorrelation at lag 'autocorr_lag_s' seconds: how periodic/regular the movement is",
    "dom_freq": "frequency (Hz) with the most power, e.g. step cadence",
    "dom_power": "power at the dominant frequency, strength of the main rhythm",
    "spec_centroid": "power-weighted mean frequency: fast vs slow movements",
    "spec_entropy": "flatness of the spectrum (1 = noise-like, 0 = one pure rhythm)",
    "band": "power inside a frequency band, e.g. band_0_1 = 0-1 Hz (posture), band_1_3 (walking)",
    "sma": "signal magnitude area of an x/y/z sensor: mean(|x|+|y|+|z|), overall activity level",
    "corr": "correlation between two axes of one sensor: coordinated movement direction",
}

DEFAULT_BANDS = ((0.0, 1.0), (1.0, 3.0), (3.0, 8.0), (8.0, 20.0))


def time_features(x: np.ndarray, rate_hz: float, autocorr_lag_s: float = 0.5) -> dict[str, float]:
    """Time-domain features of one channel in one window."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    std = float(np.std(x))
    centered = x - x.mean()
    q75, q25 = np.percentile(x, [75, 25])
    flat = std < 1e-12  # constant signal: shape statistics are undefined, report 0 instead of NaN
    z = centered / std if not flat else np.zeros(n)  # standardised signal for skewness / kurtosis
    lag = int(round(autocorr_lag_s * rate_hz))
    if flat or lag >= n:
        autocorr = 0.0
    else:
        autocorr = float(np.dot(centered[:-lag], centered[lag:]) / np.dot(centered, centered))
    duration = n / rate_hz
    peaks, _ = find_peaks(x, prominence=std) if not flat else (np.array([]), None)
    return {
        "mean": float(x.mean()),
        "std": std,
        "min": float(x.min()),
        "max": float(x.max()),
        "range": float(x.max() - x.min()),
        "median": float(np.median(x)),
        "iqr": float(q75 - q25),
        "mad": float(np.median(np.abs(x - np.median(x)))),
        "rms": float(np.sqrt(np.mean(x ** 2))),
        "energy": float(np.mean(x ** 2)),
        "skew": float(np.mean(z ** 3)),  # same as scipy.stats.skew (biased estimator)
        "kurtosis": float(np.mean(z ** 4) - 3.0) if not flat else 0.0,  # excess kurtosis, normal = 0
        "zcr": float(np.sum(np.diff(np.sign(x)) != 0) / duration),
        "mcr": float(np.sum(np.diff(np.sign(centered)) != 0) / duration),
        "n_peaks": len(peaks) / duration,
        "autocorr": autocorr,
    }


def frequency_features(x: np.ndarray, rate_hz: float, bands=DEFAULT_BANDS) -> dict[str, float]:
    """Frequency-domain features from the Welch power spectrum (mean removed first)."""
    x = np.asarray(x, dtype=float)
    freqs, power = welch(x, fs=rate_hz, nperseg=min(len(x), 256), detrend="constant")
    total = float(power.sum())
    out: dict[str, float] = {}
    if total <= 1e-20:  # constant signal: no power anywhere
        out.update(dom_freq=0.0, dom_power=0.0, spec_centroid=0.0, spec_entropy=0.0)
    else:
        k = int(np.argmax(power[1:]) + 1) if len(power) > 1 else 0  # skip the DC bin
        p = power / total
        out["dom_freq"] = float(freqs[k])
        out["dom_power"] = float(power[k])
        out["spec_centroid"] = float(np.sum(freqs * p))
        nonzero = p[p > 0]
        out["spec_entropy"] = float(-np.sum(nonzero * np.log(nonzero)) / np.log(len(p))) if len(p) > 1 else 0.0
    df = freqs[1] - freqs[0] if len(freqs) > 1 else 1.0
    for lo, hi in bands:
        mask = (freqs >= lo) & (freqs < hi)
        out[f"band_{lo:g}_{hi:g}"] = float(power[mask].sum() * df)
    return out


def triplet_features(w: pd.DataFrame, columns: list[str]) -> dict[str, float]:
    """Features that need all three axes of a sensor: SMA and inter-axis correlations."""
    out = {}
    prefixes = sorted({c.rsplit("_", 1)[0] for c in columns if c.endswith(("_x", "_y", "_z"))})
    for p in prefixes:
        axes = [f"{p}_{a}" for a in "xyz"]
        if not all(a in columns for a in axes):
            continue
        xyz = w[axes].to_numpy()
        out[f"{p}_sma"] = float(np.abs(xyz).sum(axis=1).mean())
        for a, b in (("x", "y"), ("x", "z"), ("y", "z")):
            xa, xb = w[f"{p}_{a}"].to_numpy(), w[f"{p}_{b}"].to_numpy()
            ok = xa.std() > 1e-12 and xb.std() > 1e-12
            out[f"{p}_corr_{a}{b}"] = float(np.corrcoef(xa, xb)[0, 1]) if ok else 0.0
    return out


def window_features(w: pd.DataFrame, rate_hz: float, channels: list[str], bands=DEFAULT_BANDS,
                    frequency: bool = True) -> dict[str, float]:
    """All features of one window as a flat dict {'acc_x_mean': ..., 'acc_sma': ...}."""
    row: dict[str, float] = {}
    for ch in channels:
        x = w[ch].to_numpy()
        feats = time_features(x, rate_hz)
        if frequency:
            feats.update(frequency_features(x, rate_hz, bands))
        row.update({f"{ch}_{name}": value for name, value in feats.items()})
    row.update(triplet_features(w, channels))
    return row


def extract_features(windows: list[pd.DataFrame], meta: pd.DataFrame, rate_hz: float,
                     channels: list[str] | None = None, bands=DEFAULT_BANDS, frequency: bool = True) -> pd.DataFrame:
    """Feature table: one row per window = meta columns + feature columns.

    Features are computed inside each window only, so no information flows between
    windows (and therefore none between train and test recordings).
    """
    channels = channels or signal_columns(windows[0])
    rows = [window_features(w, rate_hz, channels, bands, frequency) for w in windows]
    feats = pd.DataFrame(rows)
    return pd.concat([meta.reset_index(drop=True), feats], axis=1)


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Names of the feature columns of a feature table (everything that is not meta)."""
    meta = {"window_id", "recording_id", "subject", "label", "trial", "t_start", "t_end", "n_samples", "complete"}
    return [c for c in df.columns if c not in meta]


def group_by_channel(feature_names: list[str], channels: list[str]) -> dict[str, list[str]]:
    """{channel: [its feature columns]} for grouped permutation importance.

    'acc_x_mean' belongs to channel 'acc_x'; the 3-axis features ('acc_sma', 'acc_corr_xy')
    form the group 'acc (3-axis)'. The longest matching channel name wins (acc_mag vs acc).
    """
    groups: dict[str, list[str]] = {}
    for name in feature_names:
        matches = [ch for ch in channels if name.startswith(ch + "_")]
        key = max(matches, key=len) if matches else name.split("_")[0] + " (3-axis)"
        groups.setdefault(key, []).append(name)
    return groups
