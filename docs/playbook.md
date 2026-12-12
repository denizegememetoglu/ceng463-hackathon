# Hackathon playbook (180 minutes, 5 people)

Goal: a working, leak-free, reproducible pipeline with an honest comparison against a baseline, which every member can explain. Rules and grading: [hackathon-brief.md](hackathon-brief.md). Theory: [ml-cheatsheet.md](ml-cheatsheet.md). Sensor details: [phyphox-guide.md](phyphox-guide.md). Pre-demo check: [pitfalls-checklist.md](pitfalls-checklist.md). Practice questions: [oral-defense-qa.md](oral-defense-qa.md).

Contents: [Time plan](#time-plan) · [Roles](#roles) · [Decision rules](#decision-rules) · [Data collection protocol](#data-collection-protocol) · [Using AI assistants](#using-ai-assistants) · [Demo outline](#demo-outline) · [Checklists](#checklists) · [Device readiness](#laptop-and-phone-readiness)

## Time plan

Times are relative to the start (T+0 = 09:45). Adjust if the instructors take time for briefing or demos start before 12:45. Ask at the start when demos begin and how long each takes, then shift the plan.

| Block | Clock | Who | Output | Hard checkpoint at the end |
|---|---|---|---|---|
| T+0 to T+10 | 09:45-09:55 | all | Read the task together. Write a 5-line problem statement: input, target, task type, unit of prediction, metric, deliverable | Everyone can say the task, target and metric in one sentence |
| T+10 to T+25 | 09:55-10:10 | all, Lead decides | Plan: data plan (collection protocol or dataset split), validation scheme, baseline, 2 candidate models, who does what | Validation scheme written down **before** any modelling |
| T+25 to T+60 | 10:10-10:45 | Data + 1-2 helpers collect; others build loader and EDA on the first recording | Raw data in `data/raw/`, metadata sheet filled, loader works | **T+60: all raw data loaded into one DataFrame**; collection closed except gap-filling |
| T+60 to T+90 | 10:45-11:15 | EDA, Modelling, Eval in parallel | Plots of raw signals per class, windowing + features, Dummy baseline + one simple model in group-wise CV | **T+90: end-to-end pipeline produces a CV score and a Dummy score** (midpoint check below) |
| T+90 to T+130 | 11:15-11:55 | Modelling, Eval | 1-3 alternatives under the identical CV, light tuning, confusion matrix, error analysis | **T+130: feature freeze and model freeze** |
| T+130 to T+150 | 11:55-12:15 | Eval/Comm + Lead | Final numbers (mean ± std over folds), figures, limitations; notebook "Restart and run all" passes | Notebook re-runs from a clean kernel with the same numbers |
| T+150 to T+165 | 12:15-12:30 | all | Knowledge sync 3 + demo rehearsal (each person explains one other person's part) | Before-demo checklist ticked |
| T+165 to T+180 | 12:30-12:45 | all | Submit deliverables, demo, Q&A | Submitted with time to spare |

If the challenge gives a ready dataset (no collection), move the T+25 to T+60 block to EDA and cleaning, and use the freed time for one extra experiment or better error analysis, not for more tuning.

## Roles

Divide the work, not the knowledge. Every role has a backup who reads their code at each sync.

| Role | Owns | Backup | Must be able to explain |
|---|---|---|---|
| **Lead / integrator** | Problem statement, time keeping, single shared notebook, merges code, final "restart and run all" | Eval | The whole pipeline end to end; why each design choice was made |
| **Data acquisition** | Collection protocol, phone setup, naming, metadata sheet, `scripts/phyphox_pull.py` or manual export, data quality log | EDA | Sensor choice, sampling rate, placement, how many subjects/trials, what went wrong in collection |
| **EDA and preprocessing** | Loading (`hackkit.io.load_recordings`), plots, trimming, resampling, filtering, windowing (`hackkit.signal`), features (`hackkit.features`) | Modelling | Window length and overlap, filter choice, each feature's meaning, why preprocessing is fit inside CV |
| **Modelling** | Pipelines (`Pipeline`), baseline and candidate models, hyperparameter search | Lead | Algorithm principles, hyperparameters and their effect, why this model |
| **Evaluation and communication** | Validation scheme (`hackkit.evaluate.compare_models`), metrics, confusion matrix, error analysis, figures, demo script, limitations list | Data | Why this CV, why this metric, what the confusion matrix shows, whether gains are meaningful |

With a ready-made dataset, Data acquisition becomes "data quality and feature engineering" and supports EDA.

### Knowledge-sync points (5 minutes each, hard stop)

| When | Format | Content |
|---|---|---|
| T+25 | Lead reads the plan aloud | Problem, unit of prediction, groups (subjects), CV scheme, metric, baseline |
| T+90 | Each owner shows their cell for 1 minute | Data and features: what one row is, how windows are built, what the baseline scores |
| T+130 | Eval presents results | Model comparison table, confusion matrix, top confusions, what we will claim and not claim |
| T+150 | Rehearsal: rotate | Each member explains a part they did **not** build; others ask one question from [oral-defense-qa.md](oral-defense-qa.md) |

## Decision rules

| Situation | Rule |
|---|---|
| Start of modelling | Baseline first: `DummyClassifier(strategy="most_frequent")` or `"stratified"` / `DummyRegressor(strategy="mean")`, then one simple model (logistic regression or random forest on window features). No tuning before both run end to end |
| Choosing the validation | Decided once at T+25 from the data structure (subjects → `StratifiedGroupKFold`/`GroupKFold`/`LeaveOneGroupOut`, which is what `hackkit.evaluate.make_cv` picks; time → `TimeSeriesSplit`; i.i.d. rows → `StratifiedKFold`). Never changed after seeing scores |
| Comparing models | Same folds (fixed CV object with fixed seed), same features, same metric, same tuning budget for each model. Report mean ± std across folds |
| When to stop tuning | Stop if the gain is smaller than the fold-to-fold standard deviation, or at T+130, whichever comes first. Use the small grids in `hackkit.models.get_param_grids` (`hackkit.evaluate.tune` / `nested_cv`) or a `RandomizedSearchCV` with a small `n_iter`, not big grids |
| New feature idea | Only if it has a physical reason and can be added in under 10 minutes; test it under the same CV |
| Score looks too good (e.g. near 100%) | Assume leakage. Check: windows from one recording in both train and test? Scaler or selector fitted on all data? Label encoded in a feature (file order, timestamp)? See [pitfalls-checklist.md](pitfalls-checklist.md) |
| Running late: cut in this order | (1) extra models beyond two, (2) hyperparameter tuning, (3) fancy features, (4) pretty plots. Never cut: baseline, correct group-wise CV, confusion matrix, limitations slide, clean re-run |
| Disagreement | Lead decides within 2 minutes; record the alternative as "would try with more time" |
| Bug that blocks > 10 minutes | Escalate to Lead; fall back to the simplest working version and continue |

## Data collection protocol

Applies when you record your own data with phyphox. Background and pitfalls: [phyphox-guide.md](phyphox-guide.md). Activity ideas and recording cards: [../practice/collection-cards.md](../practice/collection-cards.md).

**Before the first recording (5 minutes)**

1. Fix the label set and its exact spelling (lowercase, no spaces: `walk`, `sit`, `jump`).
2. Fix the experiment: one built-in experiment or one self-made multi-sensor experiment, identical on all phones. Note whether acceleration is with g or without g.
3. Fix phone placement and orientation, for example "right front trouser pocket, screen facing the body, top of the phone pointing down". Write it in the metadata sheet. Use the same placement for everyone unless placement is the variable you study.
4. Fix the timing: Timed Run with a start delay (e.g. 3 s) and a fixed duration (e.g. 30 s). The delay keeps the hand movement of pressing start out of the data.
5. Plan the design: at least 3 subjects (ideally all 5) × every label × at least 2 trials. Several subjects are what make subject-wise validation (`GroupKFold`, `LeaveOneGroupOut`) possible.
6. Get verbal consent from each subject; use pseudonyms (`s01` ... `s05`), no names, faces or locations in the data. Do not record GPS or audio unless the task needs them. Do not paste personal data into external AI tools.

**Recording rules**

| Rule | Why |
|---|---|
| One recording = one subject × one label × one trial | Clean labels, and the recording is the unit for group-wise splits |
| Start a new recording per trial; do not cut one long recording into labels after the fact unless the task demands it | Avoids label errors at boundaries |
| Trim 1-2 s from both ends in code (keep the trim value in one constant) | Removes transitions, phone handling, settling |
| Keep the screen on and phyphox in the foreground during recording | On both platforms the measurement stops when the app leaves the foreground (see phyphox guide) |
| Record a short note for anything unusual (phone slipped, stopped early) | Lets you justify excluding a recording; never drop data silently |
| Vary trials only in ways you document (e.g. speed) | Uncontrolled variation is experimental bias |

**File naming (shared convention, used by the code)**

```
data/raw/<subject>/<label>_<trial>.zip      e.g. data/raw/s03/walk_2.zip
```

The `.zip` is the phyphox CSV export (choose "CSV (Comma, decimal point)"). `hackkit.io.load_recordings` parses subject, label and trial from the path. Export format details: [phyphox-export-format.md](phyphox-export-format.md).

**Getting files onto the laptop**

| Path | How | When |
|---|---|---|
| Fast path | Enable "Allow remote access" in phyphox, then on the laptop run `scripts/phyphox_pull.py`, which starts/stops the recording and saves the export directly into `data/raw/<subject>/<label>_<trial>.zip` | Phone and laptop on the same network (use a phone hotspot if the university Wi-Fi blocks device-to-device traffic) |
| Fallback | In phyphox: menu → Export Data → CSV (Comma, decimal point) → share to Google Drive, e-mail to yourself, Quick Share / AirDrop, or USB. Rename to the convention immediately | Remote access does not work |

**Metadata sheet** (one row per recording, filled during collection; copy [../practice/metadata_template.csv](../practice/metadata_template.csv) to `data/raw/metadata.csv` and delete its example row). Columns:

| recording_id | subject | label | trial | file_path | phone_model | os | placement | orientation | experiment | sampling_rate_hz | start_time | duration_s | operator | true_count | notes | consent |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s03/walk_2 | s03 | walk | 2 | data/raw/s03/walk_2.zip | Pixel 7 | Android 15 | right front pocket | screen in, top down | Acceleration (without g) | 200 | 2026-12-22T10:05:00+03:00 | 30 | s01 | | slipped at ~20 s | yes |

`recording_id` is spelled exactly like the one `hackkit.io.load_recordings` builds (`<subject>/<file stem>`), so the sheet can be merged on `recording_id`, or on `subject`, `label` and `trial`. `true_count` is only for counting tasks.

Before closing collection, count recordings per subject × label (`pd.crosstab`) and fill gaps.

## Using AI assistants

Allowed and encouraged, but you must understand and defend every line ([hackathon-brief.md](hackathon-brief.md#generative-ai-rules)).

**Good uses**: boilerplate (loading, plotting, `Pipeline` assembly), explaining an error message, listing candidate features, reviewing your code for leakage, drafting the limitations section, explaining a concept you half-remember.

**Prompting**
- Give context: the data shape, what one row is, the groups, the metric, the CV scheme, scikit-learn version. Paste `df.head()` and `df.dtypes`, not personal data.
- Ask for small, testable pieces ("a function that windows a DataFrame by recording, 2 s windows, 50% overlap, returning X, y, groups"), not a whole solution.
- Ask it to explain the code it wrote and to list its assumptions.
- Ask it to critique: "Where could this code leak information between train and test?"

**Verify before you use**

| Check | How |
|---|---|
| It runs and does what it says | Run on a tiny known input; check shapes and a few values by hand |
| No leakage | Every fitted step (scaler, imputer, selector, PCA) is inside the `Pipeline`; CV splits by group; no test data used during fitting or selection |
| API is real | Unknown function or argument → check `help()` or the scikit-learn docs; AI tools invent parameters and mix versions |
| Numbers are real | Every number in the demo comes from a cell in the final notebook, re-run from a clean kernel |
| Someone owns it | The person who pasted it explains it at the next sync |

Never paste a whole generated notebook into the deliverable. Record in a markdown cell which parts were AI-assisted if the instructors ask for it.

## Demo outline

About 5 minutes. Speaker per slide or notebook section is assigned at T+150, and every member speaks.

| # | Part | Time | Content |
|---|---|---|---|
| 1 | Problem | 0:30 | Task, target, unit of prediction, why it matters, metric |
| 2 | Data | 0:45 | How collected (sensor, rate, placement, subjects × labels × trials) or dataset description; class balance; one raw-signal plot per class |
| 3 | Method | 1:00 | Preprocessing (trim, filter, windows), features, models, validation scheme and why (group-wise by subject) |
| 4 | Results vs baseline | 1:00 | Table: Dummy vs models, macro-F1 (or task metric) mean ± std over folds; the chosen model and why |
| 5 | Error analysis | 0:45 | Confusion matrix, which classes are confused and a physical explanation; one failure example |
| 6 | Limitations | 0:30 | Few subjects, one phone placement, lab conditions, what we could not test |
| 7 | Next steps | 0:30 | More subjects, other placements, orientation-invariant features, a held-out final test |

Then Q&A: anyone can be asked anything. Answer what you know, say what you did not test, never guess numbers.

## Checklists

### Evening before

- [ ] Phone and laptop charged to 100%; chargers and a power bank packed.
- [ ] phyphox installed and updated; one full test: record 10 s, view graph, export CSV, open it on the laptop.
- [ ] Remote access tested once with a phone hotspot ([phyphox-guide.md](phyphox-guide.md#4-remote-access)).
- [ ] Repo cloned or pulled; `uv run jupyter lab` (or Colab) opens; `notebooks/00_env_check` runs green.
- [ ] Colab login works; `hackkit.zip` built (`cd src && zip -r ../hackkit.zip hackkit`) and tested once in Colab: upload, `!unzip -q -o hackkit.zip`, `import hackkit` (the repo is private and `pip install` from it fails on Colab's Python < 3.13, so the zip upload is our Colab path; see the README).
- [ ] Teams course channel opens, files download.
- [ ] Offline copies of `docs/` (this folder) and `refs/key-takeaways.md` on the laptop.
- [ ] Roles agreed; each person re-read their row in [Roles](#roles) and the [oral-defense-qa.md](oral-defense-qa.md) section for their area.
- [ ] Comfortable clothes and shoes.

### First 10 minutes

- [ ] Download the task and all files from Teams; one person reads aloud.
- [ ] Clarify with instructors: deliverables, submission place and format, demo time and length, allowed data sources, whether collection is required.
- [ ] Write the problem statement cell (input, target, task type, unit of prediction, metric, deliverable).
- [ ] Identify the groups (subjects, recordings, sessions, phones) that must not be split across train and test.
- [ ] Open one shared notebook (Lead) and agree on folder and file names.

### Midpoint (T+90)

- [ ] All data loaded; counts per subject × label checked.
- [ ] Pipeline runs end to end with group-wise CV; Dummy baseline scored with the same CV.
- [ ] At least one real model clearly above the baseline, or a written reason why not.
- [ ] No preprocessing fitted outside the CV loop.
- [ ] Remaining plan fits in the remaining time; cut list applied if not.

### Before the demo (T+150)

- [ ] [pitfalls-checklist.md](pitfalls-checklist.md) fully ticked.
- [ ] Notebook "Restart kernel and run all" passes; numbers match the slides.
- [ ] Seeds fixed (`random_state`) and package versions printed in the first cell.
- [ ] Results table: baseline vs models, mean ± std, same folds.
- [ ] Confusion matrix and one error analysis observation.
- [ ] Limitations and next steps written.
- [ ] Every member has explained a part they did not build.
- [ ] Deliverables submitted in the required format and place.

## Laptop and phone readiness

| Device | Ready means |
|---|---|
| Laptop | Charged, charger packed; repo cloned; `uv run python -c "import numpy, pandas, scipy, matplotlib, seaborn, sklearn"` works; Jupyter opens; Colab login works as backup with `hackkit.zip` on the laptop; Teams works; offline copies of these docs |
| Phone | Charged (power bank packed), battery saver off, enough storage; phyphox installed and updated; sensors tested (acceleration, gyroscope); one export done and opened on the laptop; hotspot works and you know its password; screen timeout long enough for a recording |
| Team | At least two phones with remote access tested; one laptop able to run the pull script; one person's laptop able to present (HDMI/USB-C adapter if needed) |
