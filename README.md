# CENG 463 hackathon kit

Preparation repo for the two in-class machine learning hackathons of CENG 463 (IZTECH, Fall 2026;
22 and 29 December 2026, 180 minutes, teams of five). The challenges are only revealed in class, but
the announcement points to smartphone-sensor data collected with phyphox and a complete,
methodologically sound ML pipeline. This repo holds a small, tested toolkit (`hackkit`) and notebook
templates so that the team spends the three hours on the problem, not on boilerplate. Each function
is short enough that any member can explain it. It also holds the team's notes on method, phyphox
usage, likely challenges and the oral defence.

## Setup (local, with uv)

```bash
uv sync                      # creates .venv with numpy, pandas, scipy, matplotlib, seaborn, scikit-learn, lightgbm
uv run jupyter lab           # open notebooks/00_env_check.ipynb first
```

Run everything from the repo root with `uv run ...`. `hackkit` is installed into the venv in editable mode,
and the notebooks also add `src/` to the path themselves.

## Smoke test

```bash
uv run python scripts/smoke_test.py      # plain asserts, about 1-2 minutes, exit code 0 = all good
```

It generates synthetic phyphox exports in a temporary folder and checks: the loader on every
supported format (zip in all five CSV dialects, extracted folder, single CSV, xlsx), column names,
merging/resampling (including sparse light/proximity sets and empty GPS tables as found in real
exports), that windows never cross recordings, that features have no NaN/inf, both model
comparisons (classification and regression), that every CV split is group-disjoint, that groups reach
the inner grid search, that nested CV returns one out-of-fold prediction per sample, that random CV scores at least as high as group-wise CV (the leakage demo), and
`phyphox_pull.py` against a local mock phone.

## Notebooks

| Notebook | What it is |
|---|---|
| `00_env_check.ipynb` | Library versions, a tiny training run and a plot (do this before the hackathon) |
| `01_tabular_template.ipynb` | Any CSV: config cell, EDA, missing values/outliers inside pipelines, baseline, comparison, tuning, one final test, permutation importance, limitations |
| `02_phyphox_sensor_template.ipynb` | Sensor pipeline: load, plot, trim/filter, windows, features, PCA, group-wise comparison, nested CV, confusion matrix, importance, error analysis, step/jump counting |
| `03_leakage_demo_uci_har.ipynb` | Downloads UCI HAR (about 60 MB, into `data/external/`) and shows random vs subject-wise CV: 0.983 vs 0.937 macro-F1 |
| `04_unsupervised_template.ipynb` | Scaling, PCA, k-means / GMM / DBSCAN, elbow + silhouette, ARI/NMI against labels |

All five run top to bottom (`uv run jupyter nbconvert --to notebook --execute --inplace notebooks/<nb>.ipynb`).
02 needs about 3 minutes on the i5-8265U laptop, the others under 2 (03 longer on the first run because of the download).

Synthetic demo data (5 subjects × sit/stand/walk/run/jump × 2 trials, in the real phyphox format, with
subject-specific cadence, amplitude, phone orientation and noise; subjects 2 and 4 carry the phone in a
chest pocket):

```bash
uv run python scripts/make_synthetic_phyphox.py          # -> data/synthetic/<subject>/<label>_<trial>.zip + ground_truth.csv
```

Dry run on real public data (Mock A, see [practice/dry-run/REPORT.md](practice/dry-run/REPORT.md)):
MotionSense (24 people, phone in the trouser pocket) converted into the same layout, then the 02 template
with a changed config cell, executed as `practice/dry-run/mockA_solution.ipynb`:

```bash
mkdir -p data/external/motionsense && cd data/external/motionsense
curl -LO https://raw.githubusercontent.com/mmalekzadeh/motion-sense/master/data/A_DeviceMotion_data.zip   # 70 MB, MIT license
curl -LO https://raw.githubusercontent.com/mmalekzadeh/motion-sense/master/data/data_subjects_info.csv
cd - && uv run python scripts/motionsense_to_phyphox.py    # -> data/external/mock/s01..s24/<label>_<trial>.zip (about 2 min)
```

## Data convention

```
data/raw/<subject>/<label>_<trial>.zip     e.g. data/raw/s1/walk_1.zip (phyphox "CSV (Comma, decimal point)" export)
```

An extracted folder or a single `.csv` / `.xlsx` with the same stem works too. The trial is the part after
the last underscore, so labels may contain underscores (`jumping_jacks_2`). `hackkit.io.load_recordings`
returns one long DataFrame with `recording_id` (`<subject>/<label>_<trial>`), `subject`, `label`, `trial`.
To join `practice/metadata_template.csv`, merge on `recording_id` (or on `subject`, `label` and `trial`).
`data/raw`, `data/external`, `data/processed`, `data/synthetic` and `results/`
are gitignored. **Raw recordings of classmates are personal data: do not push them to a public repo.**

The verified export format (file structure, headers, units, remote API with sources) is in
[docs/phyphox-export-format.md](docs/phyphox-export-format.md).

## Recording with `phyphox_pull.py` (remote access)

> **Untested on real hardware.** Built strictly from the official API docs and the app source code, and
> tested only against a local mock server. Try it once with a real phone before the hackathon.

1. In phyphox open the experiment (for example "Acceleration with g", or your own multi-sensor experiment),
   menu ⋮ → "Allow remote access". The app shows the URL (Android usually port 8080, iPhone port 80).
2. Laptop and phone on the same network (the phone's hotspot is safest; university Wi-Fi may block it).
3. Keep phyphox in the foreground with the screen on: leaving the app stops measurement and the server.

```bash
uv run python scripts/phyphox_pull.py --url http://192.168.43.1:8080 --check
uv run python scripts/phyphox_pull.py --url http://192.168.43.1:8080 --subject s1 --label walk --trial 1 --duration 20 --delay 3
```

It clears, counts down, starts, checks the phone every second while recording, stops, downloads the CSV
export (format index read from the phone's own page) and saves `data/raw/s1/walk_1.zip`. It refuses
to overwrite an existing file and exits with a clear message if the phone disappears mid-recording.
Standard library only, so it also runs with a plain `python3`.

## Using hackkit in Google Colab

Do not `pip install` the repo in Colab: it is private (no token in notebooks), and pip would upgrade
Colab's numpy/pandas/scikit-learn to the versions pinned in `pyproject.toml`. Upload a zip of `src/hackkit`
instead; the code runs on Python 3.10+ (syntax-checked with `ast.parse(..., feature_version=(3, 10))`).

Checked on 12 Dec 2026 against Colab's exact runtime versions (from `googlecolab/backend-info`: Python 3.13,
numpy 2.4.6, pandas 2.2.3, scipy 1.16.3, scikit-learn 1.6.1, matplotlib 3.10.0, seaborn 0.13.2,
lightgbm 4.6.0) in a throwaway local env: the smoke test passes and all five notebooks run end to end
as scripts (00: 4 s, 01: 36 s, 02: 135 s, 03: 30 s, 04: 10 s with n_jobs=2 on this laptop). The
upload cell itself has not been tried in a real Colab session yet.

1. On the laptop, from the repo root (once, and again after any change to `src/hackkit`):

   ```bash
   (cd src && zip -qr ../hackkit.zip hackkit -x '*__pycache__*')     # -> hackkit.zip, about 25 kB
   zip -qr raw.zip data/raw                                           # optional: your recordings
   ```

2. In Colab: File → Upload notebook (e.g. `notebooks/02_phyphox_sensor_template.ipynb`), then run this
   cell first and pick `hackkit.zip` (and `raw.zip`) in the file dialog:

   ```python
   import sys, zipfile
   from google.colab import files
   for name in files.upload():                 # file dialog; returns {file name: bytes}
       zipfile.ZipFile(name).extractall("/content")   # hackkit.zip -> /content/hackkit, raw.zip -> /content/data/raw
   sys.path.insert(0, "/content")
   import hackkit, numpy, pandas, sklearn
   print("hackkit", hackkit.__version__, "| numpy", numpy.__version__, "| pandas", pandas.__version__, "| sklearn", sklearn.__version__)
   ```

3. Run the notebook as usual. Its setup cell sees no `src/` folder, keeps `/content` as `ROOT`, so
   `DATA_DIR_NAME = "data/raw"` points at `/content/data/raw`. Uploaded files disappear when the
   runtime is recycled: download `results/` (or mount Google Drive) before closing.

Colab normally ships numpy, pandas, scipy, scikit-learn, matplotlib and seaborn (check with `00_env_check`;
LightGBM is optional, openpyxl is only needed for `.xlsx`). The code is written for pandas 2.2+ and 3.x
(tested with pandas 3.1 locally and 2.2.3 in the Colab-version check above) and the logistic-regression grid adapts to the scikit-learn version
(1.10 deprecated `C` in favour of `alpha`). Free Colab usually gives 2 CPU cores, so expect the heavy cells to take
about twice as long as on a 4-core laptop.

## hackkit at a glance

| Module | Main functions |
|---|---|
| `hackkit.io` | `load_phyphox(path)`, `merge_sensors(dfs, rate_hz)` (fast sensors are low-pass filtered at 0.4 × `rate_hz` before downsampling, i.e. anti-aliasing, default on; sparse light/proximity/GPS sets are held, empty sets skipped), `load_recordings(root, rate_hz, sensors)`, `read_meta(path)` |
| `hackkit.signal` | `trim`, `resample`, `butter_filter` / `filter_columns` (zero-phase), `separate_gravity`, `add_magnitude`, `sliding_windows`, `count_peaks` |
| `hackkit.features` | `extract_features(windows, meta, rate_hz)`, `FEATURE_DESCRIPTIONS`, `feature_columns`, `group_by_channel` |
| `hackkit.models` | `get_models(task)`, `get_param_grids(task)`, `QuantileClipper` |
| `hackkit.evaluate` | `N_JOBS` (parallel workers, default all cores; set `HACKKIT_N_JOBS=2` on a busy machine), `make_cv`, `compare_models`, `tune`, `nested_cv` (`return_predictions=True` for an honest confusion matrix), `leakage_demo`, `oof_predict`, `classification_summary`, `permutation_importance_cv`, `assert_group_disjoint` |
| `hackkit.plots` | raw signals, windows, PCA/t-SNE, confusion matrix, CV boxplot, learning curve, importance, feature distributions |
| `hackkit.repro` | `seed_everything`, `versions`, `save_run` (config, versions, tables, figures to `results/<timestamp>/`) |

Minimal sensor pipeline:

```python
from hackkit import io, signal as sg, features as F, evaluate as E
df = io.load_recordings("data/raw", rate_hz=50, sensors=["acc", "gyr"])   # None = every sensor in the export
df = sg.add_magnitude(sg.trim(df, 2, 2))
windows, meta = sg.sliding_windows(df, 50, window_s=2.56, overlap=0.5)
feats = F.extract_features(windows, meta, 50)
X, y, groups = feats[F.feature_columns(feats)], feats["label"], feats["subject"]
summary, folds = E.compare_models(X, y, groups)      # group-wise CV, Dummy baseline included
```

## Repo map

| Path | Content |
|---|---|
| [docs/00-announcement.md](docs/00-announcement.md) | The instructor's announcement (verbatim) |
| [docs/hackathon-brief.md](docs/hackathon-brief.md) | What is known about the hackathons and the grading |
| [docs/playbook.md](docs/playbook.md) | Minute-by-minute plan and roles for the 180 minutes |
| [docs/phyphox-guide.md](docs/phyphox-guide.md) | Using phyphox: sensors, recording, export, remote access |
| [docs/phyphox-export-format.md](docs/phyphox-export-format.md) | Verified export format and REST endpoints (with sources) |
| [docs/ml-cheatsheet.md](docs/ml-cheatsheet.md) | Methods, metrics and validation choices in one place |
| [docs/oral-defense-qa.md](docs/oral-defense-qa.md) | Questions any member may be asked, with answers |
| [docs/pitfalls-checklist.md](docs/pitfalls-checklist.md) | Leakage, validation and reporting checklist |
| [practice/README.md](practice/README.md) | Practice plan |
| [practice/likely-challenges.md](practice/likely-challenges.md) | Likely challenge types and how to approach them |
| [practice/mock-challenges.md](practice/mock-challenges.md) | Timed mock challenges |
| [refs/README.md](refs/README.md) | Reading list |
| [refs/key-takeaways.md](refs/key-takeaways.md) | One-paragraph takeaways per paper |
| [refs/refs.bib](refs/refs.bib) | BibTeX |
| [refs/pdfs/](refs/pdfs/) | Papers |
| `src/hackkit/` | The toolkit |
| `scripts/` | `make_synthetic_phyphox.py`, `phyphox_pull.py`, `motionsense_to_phyphox.py` (Mock A data), `smoke_test.py` |
| `practice/dry-run/` | Timed Mock A dry run: executed solution notebook, report (timings, results, tips) and [viva-drill.md](practice/dry-run/viva-drill.md) (13 questions answered with the dry-run numbers) |
| `notebooks/` | The five notebooks above |
