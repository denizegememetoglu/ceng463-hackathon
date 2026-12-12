# Mock A dry run and code audit (12 Dec 2026)

Mock A from `practice/mock-challenges.md` ("New Person, Same Motion"), run end to end with the kit on
real public data, plus a methodological audit of `hackkit` and the notebooks. The executed solution is
[`mockA_solution.ipynb`](mockA_solution.ipynb); its tables are also saved by the notebook under
`results/<timestamp>/` (gitignored; this run: `results/20261212-064648/`).

## 1. Setup

- **Data**: MotionSense, https://github.com/mmalekzadeh/motion-sense (repository license MIT; the
  README states no separate data license), `data/A_DeviceMotion_data.zip` (70 MB) and
  `data_subjects_info.csv`, downloaded to `data/external/motionsense/` (gitignored). 24 subjects,
  iPhone 6s in the front trouser pocket, 50 Hz, 360 trials, 7.8 h in total.
- **Conversion** (before the "day", about 2 min): `scripts/motionsense_to_phyphox.py` writes
  `data/external/mock/s01..s24/<label>_<trial>.zip` in the phyphox CSV layout (`Accelerometer.csv`
  with g, `Linear Acceleration.csv`, `Gyroscope.csv`, `meta/`). Acceleration = -(gravity +
  userAcceleration) × 9.81 (Core Motion's g units and sign turned into the Android/phyphox
  convention), t = index / 50 (the source has no time stamps). Labels: downstairs, upstairs, walk,
  jog, sit, stand; the trial number is the MotionSense trial code.
- **Way of working**: copy of `notebooks/02_phyphox_sensor_template.ipynb`; changed the config cell,
  added two EDA lines, a paired model comparison, a per-subject error analysis and the text.
  Everything else is template code. `lap()` calls log the wall-clock time of each stage.
- **Machine**: the T490s (i5-8265U, 4 cores, 16 GB) was shared with other heavy jobs (load average
  6-20, memory pressure). All final runs used `HACKKIT_N_JOBS=2` and went through the shared job
  limiter at nice 15, one at a time. **The timings are therefore upper bounds**; on a free laptop
  with all cores expect them to be clearly shorter.

## 2. Timings against the playbook time boxes

Two complete runs: run 1 with Extra Trees as the tuned model and a lighter machine load, run 2 (the
saved notebook) with LDA as the tuned model while two other heavy jobs ran.

| Stage (notebook) | Run 1 (s) | Run 2 (s) | Playbook block it belongs to |
|---|---|---|---|
| Load 360 zips (1.4 M samples, 2 sensors) | 11.5 | 19.7 | T+25-60 "all raw data loaded" |
| EDA (durations, seconds per label) | 2.0 | 3.8 | T+25-60 |
| Trim, 20 Hz low-pass, gravity split, magnitudes | 7.0 | 16.6 | T+60-90 |
| Windows (10 298 × 2.56 s, no overlap) | 3.3 | 9.0 | T+60-90 |
| Features (300 per window) | 12.8 | 30.9 | T+60-90 |
| PCA plot, feature distributions | 2.7 | 4.6 | T+60-90 |
| Model comparison (9 models × 5 subject-wise folds) | 174.2 | 448.2 | T+60-90 / T+90-130 |
| Leakage demo (random vs subject-wise) | 31.4 | 34.5 | T+90-130 |
| Nested CV (4-point grid × 3 inner × 5 outer) | 117.0 (Extra Trees) | 37.9 (LDA) | T+90-130 |
| Out-of-fold confusion matrix | 0.7 | 1.0 | T+90-130 |
| Final tuning + held-out permutation importance | 99.5 | 40.8 | T+90-130 |
| Error analysis | 0.2 | 0.5 | T+90-130 |
| **Total "Restart and run all"** | **462 (7.7 min)** | **648 (10.8 min)** | T+130-150 clean re-run |

What this means for the day:

- The pipeline itself is not the bottleneck: from loaded data to a first CV score with a Dummy
  baseline (the T+90 checkpoint) is a few minutes of compute.
- **Model comparison dominates**, and inside it one model: `HistGradientBoosting` took 41 s per fit
  in run 1 and 129 s in run 2 (6 classes, about 8 k training windows), versus 2-7 s for LDA, SVM and
  Extra Trees. `rf` and `lgbm` were already skipped (about 45 s per fit each when timed alone).
- A clean "Restart and run all" took 8-11 minutes here on 10 k windows. Own recordings (5 people ×
  a few minutes) give roughly 10x fewer windows, so the template on our own data should take a few
  minutes (02 on the synthetic data: about 3 minutes including the counting part). Still, start the
  final clean run at T+130, not at T+148.
- The first attempt with 50 % overlap (20 k windows), all 11 models and all cores had not finished
  after 20 minutes on the loaded machine and was stopped. That is the configuration a team would
  naively run; see the tips.

## 3. Results (run 2, the saved notebook)

Subject-wise `StratifiedGroupKFold` (5 folds, about 5 subjects per test fold), mean ± std over folds:

| Model | macro-F1 | balanced accuracy | fit time per fold |
|---|---|---|---|
| LDA | 0.943 ± 0.021 | 0.942 ± 0.019 | 2.2 s |
| RBF SVM | 0.941 ± 0.054 | 0.942 ± 0.048 | 4.5 s |
| Extra Trees | 0.933 ± 0.057 | 0.938 ± 0.048 | 6.7 s |
| HistGradientBoosting | 0.928 ± 0.059 | 0.931 ± 0.053 | 129 s |
| kNN | 0.927 ± 0.028 | 0.919 ± 0.028 | 0.9 s |
| Logistic regression | 0.894 ± 0.070 | 0.901 ± 0.066 | 11.6 s |
| Decision tree | 0.828 ± 0.056 | 0.839 ± 0.053 | 6.7 s |
| Gaussian NB | 0.778 ± 0.074 | 0.800 ± 0.060 | 0.5 s |
| Dummy (most frequent) | 0.064 ± 0.002 | 0.167 ± 0.000 | 0.7 s |

- **Leakage contrast** (Extra Trees, same windows): random window-level KFold 0.978 ± 0.002 vs
  subject-wise 0.933 ± 0.051 macro-F1. The windows do not overlap here, so the gap is the
  "person leak" (the model recognises each person's gait), not near-duplicate windows.
- **No clear winner**: paired on the same folds, LDA beats SVM on 1/5 folds (mean difference
  0.002 ± 0.034), Extra Trees on 2/5 (0.010 ± 0.040), HGB on 2/5 (0.015 ± 0.043). All within the
  fold-to-fold noise. LDA was tuned because it is the simplest and fastest of the top four.
- **Nested CV** (LDA, `shrinkage` in {none, auto, 0.1, 0.5}, inner 3-fold by subject): 0.936 ± 0.038.
  In fold 0 the inner best score was 0.97 but the outer score 0.87: the optimism nested CV removes.
- **Per class** (out-of-fold predictions of the nested models): sit 1.00, stand 0.99, walk 0.95,
  jog 0.94, upstairs 0.87, downstairs 0.86 F1. Most frequent confusions: walk → downstairs (82
  windows), upstairs → downstairs (66), walk → upstairs (60), upstairs → walk (51).
- **Per subject**: macro-F1 0.934 ± 0.056, from 0.79 (s10) to 0.99 (s06). In s10, 71 of 110 walk
  windows are predicted as downstairs: one person's walking looks like other people's stair descent.
  This is the number to show the "start-up": the average user is fine, some users are not.
- **Importance** (held-out folds, channel groups, macro-F1 drop): acc_y 0.10, acc_z 0.08, body_y
  0.06, gyr_y 0.04, acc_mag 0.04. The y/z axes carry the thigh orientation (sit vs stand) and the
  vertical motion (stairs).

## 4. Audit findings and changes

Every function in `src/hackkit` and every code cell of notebooks 00-04 was read. All files in
`src/hackkit` and `scripts/` parse with `ast.parse(source, feature_version=(3, 10))`; the newest API
used is `str.removeprefix` (3.9).

Already sound (and why, for the defence): imputation, scaling and quantile clipping sit inside
pipelines (fitted per training fold); filters, trimming and gravity separation run per recording;
windows are cut per recording; features use only their own window; all models are scored on the
same materialised folds, checked by `assert_group_disjoint`; `nested_cv` passes groups to the inner
search; permutation importance is computed on held-out folds; every model has a fixed `random_state`.

| # | Finding | Kind | Change |
|---|---|---|---|
| 1 | 02 built the confusion matrix and error analysis from `oof_predict` of a model tuned with `E.tune` on **all** subjects, i.e. on the same folds later used as test folds ("tuning on test folds"). | methodology | `nested_cv(..., return_predictions=True)` returns the out-of-fold predictions of the outer-fold models (tuned and trained without the test subject); 02 uses them. `E.tune` on all data is kept only for the final hyperparameters and importance, with a note that its `best_score_` is not reported. |
| 2 | Real "all sensors" phyphox exports (empty `Location.csv`, Light/Proximity with 1-8 rows) crashed `merge_sensors` or would have cut the grid to the span of a sparse sensor. | bug, real data | Continuous sensors (>= 1 Hz) define the grid; sparse ones are held at the last value; empty ones skipped; a warning names them. Details in `docs/phyphox-export-format.md` section 6. |
| 3 | No anti-aliasing: 400+ Hz sensors were interpolated straight to 50 Hz, so content above 25 Hz folded into the band. | methodology | Default on: a continuous sensor whose median rate is > 1.2 × `rate_hz` is interpolated to a uniform grid at its own rate, low-passed (zero-phase Butterworth, order 4, cutoff 0.4 × `rate_hz` = 20 Hz), then resampled. `antialias_filter=False` disables it. Smoke test: a 40 Hz tone sampled at 200 Hz leaves a 10 Hz alias of amplitude 1.0 without the filter and 0.002 with it; a 5 Hz tone passes unchanged. |
| 4 | 01 and 02 silenced every `UserWarning`, which also hid hackkit's "No groups given" leakage warning. | methodology | Only `FutureWarning` (deprecations) is filtered. |
| 5 | 01 looked at missing values, outliers and feature-target correlations on the whole table before the train/test split; `corrwith(y.astype(float))` crashed for string targets. | methodology, bug | Split moved before the detailed EDA, which now uses training rows; target correlation only for numeric or binary targets. |
| 6 | `plot_learning_curve` without shuffling: the small training subsets are the first rows of each fold, i.e. only some subjects and classes. | correctness | `shuffle=True, random_state`. |
| 7 | Feature extraction looped over windows and channels in Python: about 9 min for 20 k windows. | speed | Vectorised over windows of equal length; identical values (max relative difference 2e-13 on 600 windows incl. constant channels and incomplete windows); about 11x faster. |
| 8 | `filter_columns` used `df.loc[idx, col] = ...` per recording (22 s on 1.4 M rows). | speed | Positional numpy indexing (8 s). |
| 9 | `n_jobs=-1` hard-coded everywhere: no way to be gentle on a shared or hot laptop. | usability | `hackkit.evaluate.N_JOBS`, set from the environment variable `HACKKIT_N_JOBS` (default -1 = all cores); all CV, search, leakage-demo and learning-curve calls use it. |
| 10 | Notebook root detection only worked from `notebooks/` (the dry-run copy in `practice/dry-run/` stopped with "no data"). | usability | All notebooks walk up to the folder that contains `src/hackkit`; in Colab `ROOT` stays `/content`. |
| 11 | A cutoff at or above Nyquist gave SciPy's cryptic "critical frequencies must be 0 < Wn < 1". | usability | Clear error; `LOWPASS_HZ` in the 02 config. |
| 12 | 02 loaded every sensor of an export; no knob for slow models. | usability | `SENSORS = ["acc", "gyr"]` and `SKIP_MODELS = []` in the 02 config. |
| 13 | The LDA "grid" had a single point (`solver=svd`), so tuning LDA did nothing. | method | Grid: `solver=lsqr`, `shrinkage` in {None, auto, 0.1, 0.5}. |
| 14 | `nested_cv` ignored the notebook seed for its folds. | reproducibility | `random_state` argument; 02 passes `SEED`, so the outer folds equal the comparison folds. |

Judgement calls left as they are (be ready to defend them):

- **Model family chosen outside the nested loop**: `TUNE_MODEL` is picked after the comparison table. Nested CV covers the hyperparameters, not that choice. Small bias when the top models are within noise (as here); say so.
- **PCA / t-SNE on all windows**: exploration only, labelled as such.
- **Leakage demo with plain `KFold`**: that is the naive split people make.
- **Comparison of untuned models, then one tuned model**: fair (same folds and preprocessing), but call it "untuned comparison" on the slide.
- **Counting parameters in 02** are chosen on the recordings they are evaluated on; the notebook says so and how to fix it.
- **Two low-pass filters in 02** (20 Hz anti-aliasing in the loader for fast sensors, 20 Hz noise filter in the notebook): redundant for 400 Hz phones, but the second one is the only filter when a sensor is already at about 50 Hz.
- Sensors between 50 and 60 Hz (linear acceleration, temperature at about 56 Hz in the real exports) are not anti-alias filtered (threshold 1.2 × `rate_hz`); only content between 25 and 28 Hz could fold back.

## 5. Friction found in the dry run and what was done

| Friction | Fix |
|---|---|
| Dry-run notebook outside `notebooks/` did not find the data (root detection) | Fixed in all notebooks (finding 10) |
| Features would have taken 9 min | Vectorised (finding 7): 13-31 s for 10 k windows |
| 50 % overlap + all models + all cores: not finished after 20 min on the loaded machine | `OVERLAP = 0.0`, `SKIP_MODELS = ["rf", "lgbm"]` in the dry-run config; `HACKKIT_N_JOBS`; template knobs |
| HGB is the slowest remaining model (41-129 s per fit) | Tip below: add it to `SKIP_MODELS` when the comparison takes more than 3 minutes |
| 10-20 k window DataFrames held in memory | `del windows` after feature extraction in the dry run |
| Appending a timing call after the last line of a cell hid its table | Dry run puts `lap()` before the displayed expression |
| Colab path for a private repo | README: zip of `src/hackkit` + a copy-paste upload cell (tested by extracting the zip and importing from it locally; not run in Colab itself) |

## 6. Remaining risks

- **Own phones not tested**: the loader was checked on real Android exports from others (phyphox
  1.1.11, 1.1.12, 1.2), not on the team's phones; no real iPhone export; `phyphox_pull.py` only
  against a mock server. Record and load one file per phone before 22 Dec.
- **Colab** not run for real: Python 3.10 syntax is checked, pandas 2.2 and older scikit-learn are
  handled in code but were not executed here.
- **Timings** come from a loaded machine (see section 1); they are upper bounds, but also a warning
  that a hot, shared or battery-throttled laptop can triple them.
- **MotionSense is not phyphox data**: regular 50 Hz time stamps, iPhone 6s, converted sign. The
  irregular 400 Hz phyphox path (and the anti-aliasing) is covered by the real exports in section 6
  of `docs/phyphox-export-format.md` and by the smoke test, not by this dry run.
- Human work time was not measured (this dry run was executed by an agent, not by the team); only
  compute times are reported. The code edits needed were small: one config cell, two EDA lines and
  two new cells.

## 7. On the day, do this

1. Before 09:45: `uv run python scripts/smoke_test.py` passes on every laptop that will run code, and `hackkit.zip` is ready for Colab users.
2. First recording in hand: `hio.load_phyphox(path).keys()`, set `SENSORS` (usually `["acc", "gyr"]`), check the median time step, and look at one raw plot before collecting more.
3. Change only the config cell first (`DATA_DIR_NAME`, `SENSORS`, `TRIM_S`, `WINDOW_S`, `OVERLAP`, `TUNE_MODEL`, `SKIP_MODELS`); get to "CV score + Dummy score" by T+90.
4. If the model comparison takes more than 3 minutes: `SKIP_MODELS = ["rf", "lgbm", "hgb"]`, `OVERLAP = 0.0`, and never put a boosting model into nested CV. Laptop hot or shared: `HACKKIT_N_JOBS=2` before starting Jupyter.
5. Report the **nested** score and the confusion matrix from `nested_pred`, never from a model tuned on all data.
6. Say "within noise" when models differ by less than the fold std; show the paired comparison ("wins 1 of 5 folds").
7. Have the leakage contrast ready as a number (here 0.978 random vs 0.933 subject-wise) and explain it as the person leak.
8. Show the worst subject and the worst class pair (here walk vs stairs), not only the mean: that is the error analysis examiners ask for.
9. Read the warnings in the output (skipped or sparse sensors, no groups); they are no longer hidden.
10. Start the final "Restart and run all" at T+130; it can take 10 minutes on a busy laptop, and the numbers on the slides must come from that run (`results/<timestamp>/`).
