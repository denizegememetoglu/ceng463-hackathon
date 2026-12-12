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


def _as_rows(x) -> tuple[np.ndarray, bool]:
    """1-D signal -> one row; 2-D array -> one row per window. Returns (2-D array, was_1d)."""
    x = np.asarray(x, dtype=float)
    return (x[None, :], True) if x.ndim == 1 else (x, False)


def _unwrap(out: dict[str, np.ndarray], single: bool) -> dict:
    return {k: float(v[0]) for k, v in out.items()} if single else out


def time_features(x, rate_hz: float, autocorr_lag_s: float = 0.5) -> dict:
    """Time-domain features of one channel.

    x is one window (1-D, returns floats) or many windows of equal length stacked as rows
    (2-D, returns one array per feature). Every row is computed only from its own samples;
    the 2-D form just does the same arithmetic for all windows at once (much faster).
    """
    X, single = _as_rows(x)
    n = X.shape[1]
    std = X.std(axis=1)
    centered = X - X.mean(axis=1, keepdims=True)
    q75, q25 = np.percentile(X, [75, 25], axis=1)
    med = np.median(X, axis=1)
    flat = std < 1e-12  # constant signal: shape statistics are undefined, report 0 instead of NaN
    z = centered / np.where(flat, 1.0, std)[:, None]  # standardised signal for skewness / kurtosis
    z[flat] = 0.0
    lag = int(round(autocorr_lag_s * rate_hz))
    if lag >= n:
        autocorr = np.zeros(len(X))
    else:
        num = np.sum(centered[:, :-lag] * centered[:, lag:], axis=1)
        den = np.sum(centered ** 2, axis=1)
        autocorr = np.where(flat, 0.0, num / np.where(flat, 1.0, den))
    duration = n / rate_hz
    # peaks that stand out by at least one standard deviation (find_peaks works on one signal at a time)
    n_peaks = np.array([0 if f else len(find_peaks(row, prominence=sd)[0]) for row, sd, f in zip(X, std, flat)])
    out = {
        "mean": X.mean(axis=1),
        "std": std,
        "min": X.min(axis=1),
        "max": X.max(axis=1),
        "range": X.max(axis=1) - X.min(axis=1),
        "median": med,
        "iqr": q75 - q25,
        "mad": np.median(np.abs(X - med[:, None]), axis=1),
        "rms": np.sqrt(np.mean(X ** 2, axis=1)),
        "energy": np.mean(X ** 2, axis=1),
        "skew": np.mean(z ** 3, axis=1),  # same as scipy.stats.skew (biased estimator)
        "kurtosis": np.where(flat, 0.0, np.mean(z ** 4, axis=1) - 3.0),  # excess kurtosis, normal = 0
        "zcr": np.sum(np.diff(np.sign(X), axis=1) != 0, axis=1) / duration,
        "mcr": np.sum(np.diff(np.sign(centered), axis=1) != 0, axis=1) / duration,
        "n_peaks": n_peaks / duration,
        "autocorr": autocorr,
    }
    return _unwrap(out, single)


def frequency_features(x, rate_hz: float, bands=DEFAULT_BANDS) -> dict:
    """Frequency-domain features from the Welch power spectrum (mean removed first).

    Same input convention as time_features: one window (1-D) or many windows as rows (2-D).
    """
    X, single = _as_rows(x)
    freqs, power = welch(X, fs=rate_hz, nperseg=min(X.shape[1], 256), detrend="constant", axis=-1)
    total = power.sum(axis=1)
    silent = total <= 1e-20  # constant signal: no power anywhere -> all four features 0
    p = power / np.where(silent, 1.0, total)[:, None]
    k = np.argmax(power[:, 1:], axis=1) + 1 if power.shape[1] > 1 else np.zeros(len(X), dtype=int)  # skip DC
    logp = np.log(np.where(p > 0, p, 1.0))  # 0 * log 0 counts as 0
    entropy = -np.sum(p * logp, axis=1) / np.log(len(freqs)) if len(freqs) > 1 else np.zeros(len(X))
    out = {
        "dom_freq": np.where(silent, 0.0, freqs[k]),
        "dom_power": np.where(silent, 0.0, power[np.arange(len(X)), k]),
        "spec_centroid": np.where(silent, 0.0, p @ freqs),
        "spec_entropy": np.where(silent, 0.0, entropy),
    }
    df = freqs[1] - freqs[0] if len(freqs) > 1 else 1.0
    for lo, hi in bands:
        mask = (freqs >= lo) & (freqs < hi)
        out[f"band_{lo:g}_{hi:g}"] = power[:, mask].sum(axis=1) * df
    return _unwrap(out, single)


def _corr_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pearson correlation per row; 0 where one of the two signals is constant."""
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    sa, sb = np.sqrt((a ** 2).mean(axis=1)), np.sqrt((b ** 2).mean(axis=1))
    ok = (sa > 1e-12) & (sb > 1e-12)
    return np.where(ok, (a * b).mean(axis=1) / np.where(ok, sa * sb, 1.0), 0.0)


def _triplet_block(cube: np.ndarray, columns: list[str]) -> dict[str, np.ndarray]:
    """SMA and inter-axis correlations for every x/y/z sensor; cube has shape (windows, samples, channels)."""
    out = {}
    prefixes = sorted({c.rsplit("_", 1)[0] for c in columns if c.endswith(("_x", "_y", "_z"))})
    for p in prefixes:
        axes = [f"{p}_{a}" for a in "xyz"]
        if not all(a in columns for a in axes):
            continue
        xyz = {a: cube[:, :, columns.index(f"{p}_{a}")] for a in "xyz"}
        out[f"{p}_sma"] = (np.abs(xyz["x"]) + np.abs(xyz["y"]) + np.abs(xyz["z"])).mean(axis=1)
        for a, b in (("x", "y"), ("x", "z"), ("y", "z")):
            out[f"{p}_corr_{a}{b}"] = _corr_rows(xyz[a], xyz[b])
    return out


def triplet_features(w: pd.DataFrame, columns: list[str]) -> dict[str, float]:
    """Features that need all three axes of a sensor (one window): SMA and inter-axis correlations."""
    cube = w[list(columns)].to_numpy(dtype=float)[None, :, :]
    return {k: float(v[0]) for k, v in _triplet_block(cube, list(columns)).items()}


def _feature_block(cube: np.ndarray, rate_hz: float, channels: list[str], bands, frequency: bool) -> pd.DataFrame:
    """All features for windows of equal length; cube has shape (windows, samples, channels)."""
    cols: dict[str, np.ndarray] = {}
    for j, ch in enumerate(channels):
        feats = time_features(cube[:, :, j], rate_hz)
        if frequency:
            feats.update(frequency_features(cube[:, :, j], rate_hz, bands))
        cols.update({f"{ch}_{name}": value for name, value in feats.items()})
    cols.update(_triplet_block(cube, channels))
    return pd.DataFrame(cols)


def window_features(w: pd.DataFrame, rate_hz: float, channels: list[str], bands=DEFAULT_BANDS,
                    frequency: bool = True) -> dict[str, float]:
    """All features of one window as a flat dict {'acc_x_mean': ..., 'acc_sma': ...}."""
    cube = w[list(channels)].to_numpy(dtype=float)[None, :, :]
    return _feature_block(cube, rate_hz, list(channels), bands, frequency).iloc[0].to_dict()


def extract_features(windows: list[pd.DataFrame], meta: pd.DataFrame, rate_hz: float,
                     channels: list[str] | None = None, bands=DEFAULT_BANDS, frequency: bool = True) -> pd.DataFrame:
    """Feature table: one row per window = meta columns + feature columns.

    Features are computed inside each window only, so no information flows between
    windows (and therefore none between train and test recordings). For speed, windows of
    the same length are stacked into one array and processed together; the result is the
    same as calling window_features on every window.
    """
    channels = list(channels or signal_columns(windows[0]))
    lengths = np.array([len(w) for w in windows])
    blocks = []
    for n in np.unique(lengths):  # normally one length; incomplete last windows form extra groups
        idx = np.flatnonzero(lengths == n)
        cube = np.stack([windows[i][channels].to_numpy(dtype=float) for i in idx])
        blocks.append(_feature_block(cube, rate_hz, channels, bands, frequency).set_index(idx))
    feats = pd.concat(blocks).sort_index().reset_index(drop=True)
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
