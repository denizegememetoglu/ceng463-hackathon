"""Smoke test for hackkit and the scripts. Plain asserts, no pytest. Exit code 0 = all good.

Run from the repo root:  uv run python scripts/smoke_test.py
Everything happens in a temporary folder with freshly generated synthetic data (offline).
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import threading
import time
import warnings
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import matplotlib

matplotlib.use("Agg")  # no windows during tests
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import make_synthetic_phyphox as syn  # noqa: E402
import phyphox_pull  # noqa: E402
from hackkit import evaluate as E  # noqa: E402
from hackkit import features as F  # noqa: E402
from hackkit import io as hio  # noqa: E402
from hackkit import models as M  # noqa: E402
from hackkit import signal as sg  # noqa: E402
from sklearn.model_selection import GroupKFold, KFold  # noqa: E402

warnings.filterwarnings("ignore")
RESULTS: list[str] = []


def check(name: str):
    """Decorator: run a test, print PASS/FAIL, remember failures."""
    def wrap(fn):
        start = time.time()
        try:
            fn()
            print(f"PASS  {name}  ({time.time() - start:.1f} s)")
        except Exception as e:  # noqa: BLE001 - we want to report every failure
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
            RESULTS.append(name)
        return fn
    return wrap


# temporary files live inside the repo (gitignored) and are deleted at the end
(ROOT / ".smoke_tmp").mkdir(exist_ok=True)
TMP = Path(tempfile.mkdtemp(prefix="run_", dir=ROOT / ".smoke_tmp"))
RNG = np.random.default_rng(1)
SUBJ = syn.make_subject(RNG, "thigh")
SETS, _ = syn.make_recording("walk", SUBJ, RNG, duration=8.0)


# ------------------------------------------------------------------ loader formats
@check("loader: zip in all five CSV dialects")
def _():
    for sep, dec in ((",", "."), ("\t", "."), (";", "."), ("\t", ","), (";", ",")):
        path = TMP / f"dialect_{ord(sep)}_{ord(dec)}.zip"
        syn.write_zip(path, SETS, sep, dec)
        d = hio.load_phyphox(path)
        assert set(d) == {"acc", "gyr"}, d.keys()
        assert list(d["acc"].columns) == ["t", "acc_x", "acc_y", "acc_z"]
        ref = SETS["Accelerometer"][1]
        assert np.allclose(d["acc"]["acc_x"].to_numpy(), ref[:, 1], rtol=1e-8), (sep, dec)
        assert "time" in hio.read_meta(path)


@check("loader: built-in 'Raw Data' export, padding NaN, extracted folder, single CSV, xlsx")
def _():
    cols = ["Time (s)", "Linear Acceleration x (m/s^2)", "Linear Acceleration y (m/s^2)",
            "Linear Acceleration z (m/s^2)", "Absolute acceleration (m/s^2)"]
    data = np.column_stack([np.arange(5) * 0.01, np.ones((5, 4))])
    data[-1, 1:] = np.nan  # phyphox pads short columns with NaN
    data = np.vstack([data, [np.nan, 1, 1, 1, 1]])  # a row with no time stamp must be dropped
    text = syn.to_phyphox_csv(cols, data)
    assert text.splitlines()[0].startswith('"Time (s)","Linear Acceleration x (m/s^2)"')
    syn.write_zip(TMP / "builtin.zip", {"Raw Data": (cols, data)})
    d = hio.load_phyphox(TMP / "builtin.zip")
    assert list(d) == ["lacc"] and list(d["lacc"].columns) == ["t", "lacc_x", "lacc_y", "lacc_z", "lacc_abs"]
    assert len(d["lacc"]) == 5
    # extracted folder (meta/ must be ignored)
    folder = TMP / "extracted"
    with zipfile.ZipFile(TMP / "dialect_44_46.zip") as zf:
        zf.extractall(folder)
    assert set(hio.load_phyphox(folder)) == {"acc", "gyr"}
    # single CSV (in-app graph export)
    (TMP / "single.csv").write_text(text)
    assert list(hio.load_phyphox(TMP / "single.csv")) == ["lacc"]
    # xlsx: one sheet per set, metadata sheets, 'NaN' strings as padding
    with pd.ExcelWriter(TMP / "export.xlsx") as xl:
        for name, (c, arr) in SETS.items():
            df = pd.DataFrame(arr, columns=c).astype(object)
            df.iloc[-1, 1] = "NaN"
            df.to_excel(xl, sheet_name=name, index=False)
        pd.DataFrame({"property": ["version"], "value": ["1.2.1"]}).to_excel(xl, sheet_name="Metadata Device", index=False)
    d = hio.load_phyphox(TMP / "export.xlsx")
    assert set(d) == {"acc", "gyr"} and d["acc"]["acc_x"].isna().sum() == 1


@check("column normalisation")
def _():
    n = hio.normalise_columns
    assert n(["Time (s)", "Acceleration x (m/s^2)", "Absolute acceleration (m/s^2)"]) == ["t", "acc_x", "acc_abs"]
    assert n(["Time (s)", "Gyroscope z (rad/s)", "Absolute (rad/s)"]) == ["t", "gyr_z", "gyr_abs"]
    assert n(["Time (s)", "Magnetic field x (µT)"]) == n(["Time (s)", "Magnetic Field x (µT)"]) == ["t", "mag_x"]
    assert n(["Time (s)", "Acceleration x (m/s^2)"], set_name="Gravity") == ["t", "grav_x"]
    assert n(["Time (s)", "Pressure (hPa)", "Horizontal Accuracy (m)"]) == ["t", "pressure", "horizontal_accuracy"]
    assert n(["x", "x"]) == ["x", "x_2"]


# ------------------------------------------------------------------ merge / resample
@check("merge_sensors: sparse event sensors are held, empty tables skipped (as in real 'all sensors' exports)")
def _():
    t = np.arange(0, 10, 0.004)  # 250 Hz accelerometer
    dfs = {
        "acc": pd.DataFrame({"t": t, "acc_x": np.sin(t), "acc_y": 0.0, "acc_z": 9.81}),
        "illuminance": pd.DataFrame({"t": [0.0, 3.0, 7.5], "illuminance": [400.0, 250.0, 10.0]}),  # on change only
        "distance": pd.DataFrame({"t": [0.1], "distance": [5.0]}),  # proximity: one row
        "location": pd.DataFrame({"t": [], "latitude": []}),  # header only: no GPS fix
    }
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        m = hio.merge_sensors(dfs, 50)
    assert m["t"].min() == 0.0 and m["t"].max() > 9.9, "sparse sensors must not shrink the time span"
    assert "latitude" not in m.columns
    lux = m.set_index(m["t"].round(2))["illuminance"]
    assert lux[2.0] == 400.0 and lux[3.0] == 250.0 and lux[9.0] == 10.0  # zero-order hold
    assert (m["distance"] == 5.0).all()
    assert any("sparse" in str(w.message) for w in caught) and any("empty" in str(w.message) for w in caught)
    try:
        hio.merge_sensors({"distance": dfs["distance"]}, 50)
        raise AssertionError("expected ValueError without a continuous sensor")
    except ValueError:
        pass


@check("anti-aliasing: a 40 Hz tone sampled at 200 Hz does not alias to 10 Hz after resampling to 50 Hz")
def _():
    t = np.arange(0, 20, 1 / 200)
    tone = {"acc": pd.DataFrame({"t": t, "acc_x": np.sin(2 * np.pi * 40 * t) + np.sin(2 * np.pi * 5 * t),
                                 "acc_y": 0.0, "acc_z": 9.81})}

    def amplitude(m, f):  # amplitude of the f Hz component of acc_x (away from the edges)
        x = m["acc_x"].to_numpy()[100:-100]
        spec = np.abs(np.fft.rfft(x)) * 2 / len(x)
        return spec[np.argmin(np.abs(np.fft.rfftfreq(len(x), 1 / 50) - f))]

    raw_merge = hio.merge_sensors(tone, 50, antialias_filter=False)
    clean = hio.merge_sensors(tone, 50)  # default: anti-aliasing on
    assert amplitude(raw_merge, 10) > 0.5, "test setup: without the filter the alias must be visible"
    assert amplitude(clean, 10) < 0.02, amplitude(clean, 10)
    assert abs(amplitude(clean, 5) - 1) < 0.05  # the 5 Hz movement band passes unchanged
    slow = {"acc": pd.DataFrame({"t": np.arange(0, 5, 1 / 50), "acc_x": 1.0, "acc_y": 0.0, "acc_z": 0.0})}
    assert hio.antialias(slow["acc"], 50) is slow["acc"]  # not faster than the target: untouched


@check("merge_sensors and resample are exact for linear signals")
def _():
    t1 = np.sort(RNG.uniform(0, 10, 900))
    t2 = np.sort(RNG.uniform(0.5, 9.5, 400))
    dfs = {"a": pd.DataFrame({"t": t1, "a": 2 * t1 + 1}), "b": pd.DataFrame({"t": t2, "b": -t2})}
    m = hio.merge_sensors(dfs, rate_hz=50, antialias_filter=False)  # interpolation alone
    assert m["t"].min() >= t2.min() - 1e-9 and m["t"].max() <= t2.max() + 1e-9  # only the overlap, no extrapolation
    assert np.allclose(np.diff(m["t"]), 1 / 50)
    assert np.allclose(m["a"], 2 * m["t"] + 1) and np.allclose(m["b"], -m["t"])


# ------------------------------------------------------------------ recordings, windows, features
DATA = TMP / "raw"
TRUTH = syn.generate(DATA, n_subjects=4, n_trials=1, duration=14.0, seed=3)
(DATA / "s1" / "jumping_jacks_7.zip").write_bytes((DATA / "s1" / "jump_1.zip").read_bytes())
LONG = hio.load_recordings(DATA, rate_hz=50)


@check("load_recordings: meta columns and label/trial parsing")
def _():
    assert list(LONG.columns[:5]) == ["recording_id", "subject", "label", "trial", "t"]
    assert LONG["recording_id"].nunique() == 4 * 5 + 1
    jj = LONG[LONG["recording_id"] == "s1/jumping_jacks_7"]
    assert (jj["label"] == "jumping_jacks").all() and (jj["trial"] == 7).all()


LONG = LONG[LONG["label"] != "jumping_jacks"].reset_index(drop=True)
PROC = sg.add_magnitude(sg.trim(LONG, 1.5, 1.5))
PROC = sg.filter_columns(PROC, ["acc_x", "acc_y", "acc_z", "acc_mag"], 50, 20.0, "low")
PROC = sg.separate_gravity(PROC, 50)
WINDOWS, META = sg.sliding_windows(PROC, 50, window_s=2.0, overlap=0.5)
FEATS = F.extract_features(WINDOWS, META, 50)
X = FEATS[F.feature_columns(FEATS)]
Y = FEATS["label"]
G = FEATS["subject"]


@check("trim removes the edges of every recording")
def _():
    for rid, g in PROC.groupby("recording_id"):
        orig = LONG[LONG["recording_id"] == rid]["t"]
        assert g["t"].min() >= orig.min() + 1.5 - 1e-9 and g["t"].max() <= orig.max() - 1.5 + 1e-9


@check("windows never cross recordings, have fixed length, carry meta")
def _():
    for w, (_, row) in zip(WINDOWS, META.iterrows()):
        assert w["recording_id"].nunique() == 1 and w["recording_id"].iloc[0] == row["recording_id"]
        assert len(w) == 100 and row["complete"]
    assert {"recording_id", "subject", "label", "t_start"} <= set(META.columns)
    _, meta2 = sg.sliding_windows(PROC, 50, window_s=2.0, overlap=0.5, drop_incomplete=False)
    assert len(meta2) >= len(META) and (~meta2["complete"]).sum() >= 1


@check("features: no NaN/inf, one row per window, also on a constant signal")
def _():
    assert len(FEATS) == len(WINDOWS)
    assert np.isfinite(X.to_numpy()).all()
    const = pd.DataFrame({"t": np.arange(100) / 50, "c_x": 1.0, "c_y": 0.0, "c_z": 2.0})
    row = F.window_features(const, 50, ["c_x", "c_y", "c_z"])
    assert all(np.isfinite(v) for v in row.values())


@check("count_peaks finds the synthetic jumps")
def _():
    errors = []
    for rid, g in LONG[LONG["label"] == "jump"].groupby("recording_id"):
        mag = sg.butter_filter(np.sqrt(g["acc_x"] ** 2 + g["acc_y"] ** 2 + g["acc_z"] ** 2), 50, 10.0)
        n = len(sg.count_peaks(mag, 50, min_interval_s=0.4, prominence=8.0))
        errors.append(abs(n - TRUTH.set_index("recording_id").loc[rid, "n_events"]))
    assert max(errors) <= 2, errors  # edges (handling noise) may add one or two


@check("QuantileClipper learns limits on the training data only")
def _():
    train = np.arange(101, dtype=float).reshape(-1, 1)
    clip = M.QuantileClipper(0.05, 0.95).fit(train)
    assert np.allclose(clip.transform([[-1000.0], [50.0], [1000.0]]).ravel(), [5.0, 50.0, 95.0])


# ------------------------------------------------------------------ evaluation
@check("every CV split is group-disjoint; assert_group_disjoint catches leaks")
def _():
    for task in ("classification", "regression"):
        cv = E.make_cv(task, G, n_splits=3)
        assert E.assert_group_disjoint(E.get_splits(cv, X, Y, G), G) == 3
    assert type(E.make_cv("classification", G, n_splits=10)).__name__ == "LeaveOneGroupOut"
    leaky = list(KFold(3, shuffle=True, random_state=0).split(X))
    try:
        E.assert_group_disjoint(leaky, G)
        raise RuntimeError("leak not detected")
    except AssertionError:
        pass


@check("compare_models: classification and regression, dummy baseline included")
def _():
    small = {k: v for k, v in M.get_models("classification").items() if k in ("logreg", "rf", "lgbm")}
    summary, folds = E.compare_models(X, Y, G, "classification", models=small)
    assert "dummy" in set(summary["model"]) and {"f1_macro_mean", "f1_macro"} <= set(summary.columns)
    best = summary.iloc[0]["f1_macro_mean"]
    assert best > summary.set_index("model").loc["dummy", "f1_macro_mean"]
    assert len(folds) == len(summary) * folds["fold"].nunique()
    y_reg = FEATS["acc_mag_std"].to_numpy() * 2 + RNG.normal(0, 0.1, len(FEATS))
    X_reg = X.drop(columns=[c for c in X.columns if c.startswith("acc_mag")])
    reg = {k: v for k, v in M.get_models("regression").items() if k in ("ridge", "rf")}
    summary_r, _ = E.compare_models(X_reg, y_reg, G, "regression", models=reg)
    assert {"mae_mean", "rmse_mean", "r2_mean"} <= set(summary_r.columns)
    assert (summary_r["mae_mean"] >= 0).all() and summary_r.iloc[0]["model"] != "dummy"


@check("nested CV and tuning pass groups to the inner search")
def _():
    model = M.get_models()["logreg"]
    nested, pred = E.nested_cv(model, M.logreg_strength_grid(), X, Y, G, outer_splits=4, inner_splits=3,
                               return_predictions=True)
    assert len(nested) == 4 and nested["outer_score"].between(0, 1).all()
    assert len(pred) == len(Y) and set(pred) <= set(Y)  # one out-of-fold prediction per sample
    search = E.tune(model, M.logreg_strength_grid(), X, Y, G)
    assert hasattr(search, "best_estimator_")

    class RecordingGroupKFold(GroupKFold):
        """GroupKFold that records the groups it receives, to prove they reach the inner CV."""
        seen: list = []

        def split(self, X, y=None, groups=None):
            assert groups is not None, "inner CV received no groups"
            RecordingGroupKFold.seen.append(set(np.asarray(groups)))
            return super().split(X, y, groups)

    outer_train = G != G.iloc[0]  # hold out one subject like an outer fold would
    from sklearn.model_selection import GridSearchCV
    GridSearchCV(model, M.logreg_strength_grid(), cv=RecordingGroupKFold(3)).fit(
        X[outer_train], Y[outer_train], groups=G[outer_train].to_numpy())
    assert RecordingGroupKFold.seen and G.iloc[0] not in RecordingGroupKFold.seen[0]
    # without groups a group-wise inner CV must fail loudly, never silently ignore the groups
    try:
        GridSearchCV(model, M.logreg_strength_grid(), cv=GroupKFold(3)).fit(X, Y)
        raise RuntimeError("group splitter ran without groups")
    except ValueError:
        pass


@check("leakage_demo: random KFold >= group-wise CV")
def _():
    res = E.leakage_demo(X, Y, G).set_index("scheme")["mean"]
    print(f"      random {res.iloc[0]:.3f} vs group {res.iloc[1]:.3f}")
    assert res["random KFold (leaky)"] >= res["group-wise CV (honest)"]


@check("out-of-fold predictions, confusion matrix, held-out permutation importance, plots")
def _():
    from hackkit import plots as P
    rf = M.get_models()["rf"]
    oof = E.oof_predict(rf, X, Y, G)
    report, cm = E.classification_summary(Y, oof)
    assert cm.to_numpy().sum() == len(Y) and "macro avg" in report
    imp = E.permutation_importance_cv(rf, X.iloc[:, :12], Y, G, n_repeats=2)
    assert len(imp) == 12
    channels = ["acc_x", "acc_y", "acc_z", "acc_mag"]
    grouped = F.group_by_channel([c for c in X.columns if c.startswith("acc_")], channels)
    assert {"acc_x", "acc_mag", "acc (3-axis)"} <= set(grouped) and "acc_mag_mean" in grouped["acc_mag"]
    imp_g = E.permutation_importance_cv(rf, X, Y, G, n_repeats=2, feature_groups=grouped)
    assert set(imp_g["feature"]) == set(grouped) and imp_g["importance_mean"].max() > 0
    for fig in (P.plot_confusion(Y, oof), P.plot_importance(imp), P.plot_embedding(X, Y),
                P.plot_windows(WINDOWS, META, "acc_mag"), P.plot_raw_by_label(PROC, ["acc_mag"])):
        assert fig.axes


# ------------------------------------------------------------------ phyphox_pull against a mock phone
class MockPhyphox(BaseHTTPRequestHandler):
    """Imitates the documented endpoints: /, /config, /get, /control, /export.

    The format list on '/' is deliberately in a different order than in the real apps, to prove
    that phyphox_pull reads the index from the page instead of hard-coding it.
    mode: 'ok', 'vanish' (phone stops answering while measuring) or 'stops' (measurement ends early).
    """
    measuring = False
    export_zip = b""
    mode = "ok"
    formats = ["Excel", "CSV (Tabulator, decimal point)", "CSV (Semicolon, decimal point)",
               "CSV (Comma, decimal point)"]
    last_format = None

    def log_message(self, *args):  # keep the test output clean
        pass

    def _send(self, body: bytes, ctype: str = "application/json"):
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query, keep_blank_values=True).items()}
        cls = MockPhyphox
        if url.path == "/":
            options = "".join(f'<option value="{i}">{n}</option>\n' for i, n in enumerate(cls.formats))
            self._send(f"<html><select id='exportFormat'>{options}</select></html>".encode(), "text/html")
        elif url.path == "/config":
            cfg = {"title": "Mock", "localTitle": "Mock", "buffers": [{"name": "accX", "size": 0}],
                   "export": [{"set": "Accelerometer", "sources": [{"label": "Time (s)", "buffer": "acc_time"}]}]}
            self._send(json.dumps(cfg).encode())
        elif url.path == "/get":
            if cls.measuring and cls.mode == "vanish":
                self.close_connection = True  # drop the connection without an answer, like a phone gone to sleep
                return
            measuring = cls.measuring and cls.mode != "stops"
            self._send(json.dumps({"buffer": {}, "status": {"session": "x", "measuring": measuring,
                                                            "timedRun": False, "countDown": 0}}).encode())
        elif url.path == "/control":
            cmd = q.get("cmd")
            if cmd in ("start", "stop", "clear"):
                cls.measuring = cmd == "start"
                self._send(b'{"result": true}')
            else:
                self._send(b'{"result": false}')
        elif url.path == "/export":
            fmt = q.get("format", "")
            if fmt.isdigit() and 0 < int(fmt) < len(cls.formats):
                cls.last_format = int(fmt)
                self._send(cls.export_zip, "application/zip")
            else:
                self._send(b'{"error": "Format out of range."}')
        else:
            self.send_error(404)


@check("phyphox_pull against a local mock server (--check, record, format lookup, no overwrite, errors)")
def _():
    MockPhyphox.export_zip = (TMP / "dialect_44_46.zip").read_bytes()
    server = ThreadingHTTPServer(("127.0.0.1", 0), MockPhyphox)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    root = TMP / "pulled"
    base = ["--url", url, "--subject", "s9", "--duration", "1.2", "--delay", "0", "--root", str(root)]
    try:
        assert phyphox_pull.main(["--url", url, "--check"]) == 0
        args = base + ["--label", "walk", "--trial", "1"]
        assert phyphox_pull.main(args) == 0
        assert MockPhyphox.last_format == 3  # index read from the page, not hard-coded
        out = root / "s9" / "walk_1.zip"
        assert set(hio.load_phyphox(out)) == {"acc", "gyr"} and not MockPhyphox.measuring
        assert phyphox_pull.main(args) == 1  # refuses to overwrite
        for mode, trial in (("vanish", "2"), ("stops", "3")):  # phone gone / measurement stopped mid-recording
            MockPhyphox.mode = mode
            assert phyphox_pull.main(base + ["--label", "walk", "--trial", trial]) == 1, mode
            assert not (root / "s9" / f"walk_{trial}.zip").exists()
        MockPhyphox.mode = "ok"
        try:
            phyphox_pull.record(url, root / "x.zip", 0.0, 0.0, fmt=9)
            raise RuntimeError("bad format not detected")
        except phyphox_pull.PhyphoxError:
            pass
        assert phyphox_pull.main(["--url", "http://127.0.0.1:9", "--check"]) == 1  # nothing listens there
    finally:
        server.shutdown()


shutil.rmtree(TMP, ignore_errors=True)
print()
if RESULTS:
    print(f"{len(RESULTS)} check(s) FAILED: {RESULTS}")
    sys.exit(1)
print("ALL CHECKS PASSED")
