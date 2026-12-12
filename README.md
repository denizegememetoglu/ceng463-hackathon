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
uv run python scripts/smoke_test.py      # plain asserts, about 1 minute, exit code 0 = all good
```

It generates synthetic phyphox exports in a temporary folder and checks: the loader on every
supported format (zip in all five CSV dialects, extracted folder, single CSV, xlsx), column names,
merging/resampling, that windows never cross recordings, that features have no NaN/inf, both model
comparisons (classification and regression), that every CV split is group-disjoint, that groups reach
the inner grid search, that random CV scores at least as high as group-wise CV (the leakage demo), and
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
02 needs about 3-4 minutes on a laptop, the others under 2.

Synthetic demo data (5 subjects × sit/stand/walk/run/jump × 2 trials, in the real phyphox format, with
subject-specific cadence, amplitude, phone orientation and noise; subjects 2 and 4 carry the phone in a
chest pocket):

```bash
uv run python scripts/make_synthetic_phyphox.py          # -> data/synthetic/<subject>/<label>_<trial>.zip + ground_truth.csv
```

## Data convention

```
data/raw/<subject>/<label>_<trial>.zip     e.g. data/raw/s1/walk_1.zip (phyphox "CSV (Comma, decimal point)" export)
```

An extracted folder or a single `.csv` / `.xlsx` with the same stem works too. The trial is the part after
the last underscore, so labels may contain underscores (`jumping_jacks_2`). `hackkit.io.load_recordings`
returns one long DataFrame with `recording_id` (`<subject>/<label>_<trial>`), `subject`, `label`, `trial`.
To join `practice/metadata_template.csv`, merge on `subject`, `label` and `trial` (its `recording_id`
is spelled differently). `data/raw`, `data/external`, `data/processed`, `data/synthetic` and `results/`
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

Option A, upload (works offline from GitHub):

```bash
cd src && zip -r ../hackkit.zip hackkit      # on the laptop
```

```python
# in Colab: upload hackkit.zip with the file browser, then
!unzip -q -o hackkit.zip
import hackkit                                  # /content is on sys.path
```

Option B, once the repo is pushed (replace the URL; a private repo needs a token). Note that
`pyproject.toml` declares `requires-python >= 3.13`, so pip refuses this on an older Colab Python; use
option A there (the code itself only needs Python 3.10+):

```python
!pip install -q "git+https://github.com/<user>/ceng463-hackathon.git"
import hackkit
```

Colab normally ships numpy, pandas, scipy, scikit-learn, matplotlib and seaborn (check with `00_env_check`;
LightGBM is optional, openpyxl is only needed for `.xlsx`). The code is written for pandas 2.2+ and 3.x
(tested here only with pandas 3.1) and the logistic-regression grid adapts to the scikit-learn version
(1.10 deprecated `C` in favour of `alpha`). Upload data the same way, or mount Google Drive.

## hackkit at a glance

| Module | Main functions |
|---|---|
| `hackkit.io` | `load_phyphox(path)`, `merge_sensors(dfs, rate_hz)`, `load_recordings(root, rate_hz)`, `read_meta(path)` |
| `hackkit.signal` | `trim`, `resample`, `butter_filter` / `filter_columns` (zero-phase), `separate_gravity`, `add_magnitude`, `sliding_windows`, `count_peaks` |
| `hackkit.features` | `extract_features(windows, meta, rate_hz)`, `FEATURE_DESCRIPTIONS`, `feature_columns`, `group_by_channel` |
| `hackkit.models` | `get_models(task)`, `get_param_grids(task)`, `QuantileClipper` |
| `hackkit.evaluate` | `make_cv`, `compare_models`, `tune`, `nested_cv`, `leakage_demo`, `oof_predict`, `classification_summary`, `permutation_importance_cv`, `assert_group_disjoint` |
| `hackkit.plots` | raw signals, windows, PCA/t-SNE, confusion matrix, CV boxplot, learning curve, importance, feature distributions |
| `hackkit.repro` | `seed_everything`, `versions`, `save_run` (config, versions, tables, figures to `results/<timestamp>/`) |

Minimal sensor pipeline:

```python
from hackkit import io, signal as sg, features as F, evaluate as E
df = io.load_recordings("data/raw", rate_hz=50)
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
| `scripts/` | `make_synthetic_phyphox.py`, `phyphox_pull.py`, `smoke_test.py` |
| `notebooks/` | The five notebooks above |
