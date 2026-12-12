# Likely challenges and attack plans

Ranking is our judgement from the announcement hints (phyphox, "light physical movement or interactive data collection", 3 hours, teams of 5, Colab + scikit-learn, methodology over accuracy) and the public calibration in [calibration.md](calibration.md). It is a guess, not inside information. Workflow details live in [../docs/playbook.md](../docs/playbook.md), the pre-demo red-flag list in [../docs/pitfalls-checklist.md](../docs/pitfalls-checklist.md), and the phone side in [../docs/phyphox-guide.md](../docs/phyphox-guide.md).

## First 10 minutes: decision tree

```
Challenge announced (read the whole statement + starter notebook on Teams, all 5 of you, 3 min)
│
├─ Q1. Where does the data come from?
│    ├─ We collect it with phyphox ──► protocol card (collection-cards.md), pilot recording during planning, full collection from minute 25
│    ├─ Instructors give a dataset ──► load it, check shape / labels / subject column by minute 15
│    └─ Both ──► split the team: 2 collect, 3 explore the given data
│
├─ Q2. What is ONE prediction? (write it on the board in one sentence)
│    ├─ a label per time window ───► windowed classification
│    ├─ a label per recording/gesture ► segment classification (1 recording = 1 sample)
│    ├─ a number (count, speed, length, period) ► regression or signal processing + regression
│    └─ no labels ─────────────────► clustering / anomaly detection
│
├─ Q3. What is the independent unit? (decides the CV split — say it out loud)
│    ├─ person ─► GroupKFold / LeaveOneGroupOut on subject   (default for anything human)
│    ├─ recording ─► GroupKFold on recording_id              (if only one person)
│    └─ truly i.i.d. rows ─► StratifiedKFold                 (rare with sensor data)
│
├─ Q4. Metric + baseline (fix BEFORE modelling)
│    ├─ classification ─► macro-F1 + balanced accuracy + confusion matrix; DummyClassifier
│    ├─ regression ─► MAE (+ RMSE, R²); DummyRegressor(mean) and a one-feature physics/heuristic
│    └─ counting ─► absolute count error per recording; naive "average count" baseline
│
└─ Q5. Roles and clock (see README.md), then go.
     t=0-10 understand │ 10-25 plan + pilot │ 25-60 collect/load + EDA │ 60-90 windows, features, Dummy + 1 model in group CV
     90-130 alternatives, light tuning, error analysis │ 130-150 final numbers, figures, clean run │ 150-165 sync + rehearsal │ 165-180 submit + demo
```

Hard stops (same as [../docs/playbook.md](../docs/playbook.md#time-plan)): by minute 60 all data is loaded into one DataFrame; by minute 90 the pipeline gives a group-wise CV score and a Dummy score; by minute 130 features and models are frozen; by minute 150 "Restart and run all" passes. Anything after that is a bonus.

Default answers if unsure: windows of 2.5 s with 50% overlap, features from the magnitude signal plus per-axis statistics, models Dummy / logistic regression / random forest (optionally k-NN or SVM), group CV by subject, macro-F1.

File naming (shared convention): `data/raw/<subject>/<label>_<trial>.zip`, for example `data/raw/s03/walk_02.zip`. Use **hyphens inside labels** (`stairs-up_01.zip`). Underscores would also parse, because `hackkit.io` takes the trial as the part after the last underscore, but hyphens keep file names unambiguous to humans. Subjects are `s01`..`s05`. Fill one row of [metadata_template.csv](metadata_template.csv) per recording.

## Ranking at a glance

| # | Challenge type | Likelihood | Why |
|---|---|---|---|
| 1 | Human activity recognition (sit/stand/walk/stairs/jump/run) | High | The canonical phone-sensor ML task; matches "light physical movement"; closest public analogues (ELEC 390, Mendeley phyphox dataset) are exactly this |
| 2 | Exercise recognition + repetition counting | High | "Comfortable clothing, no sports equipment" fits squats / jumping jacks; adds a counting/regression twist |
| 3 | Air-gesture recognition (phone in hand) | Medium-high | "Interactive data collection", works inside a classroom, quick to record many samples |
| 4 | Analyse a dataset the instructors provide (sensor or tabular) | Medium-high | "Supplementary datasets ... on Teams"; easy to grade fairly; may be pooled class data |
| 5 | Phone placement detection (pocket / hand / bag / desk) | Medium | Cheap to collect, clear leakage traps (same walk recorded once) |
| 6 | Person identification from gait | Medium | Instructor has a movement-measurement paper; privacy angle; tests split logic |
| 7 | Unsupervised clustering of movement data (+ PCA) | Medium | Clustering and dimensionality reduction are syllabus items |
| 8 | Step counting / walking speed or step length regression | Medium-low | Needs measured ground truth (corridor length, stopwatch) |
| 9 | Fall / sudden-event (anomaly) detection | Low-medium | Imbalanced classes, good metric discussion; real falls are unsafe, so simulated |
| 10 | Floor / elevator / stairs detection with barometer | Low | Needs building access; many Android phones lack a pressure sensor |
| 11 | Pendulum or spring physics regression | Low | phyphox built-ins exist, but it is physics more than ML |
| 12 | Audio event classification with the microphone | Low | Noisy shared room, privacy of recorded speech |

---

## 1. Human activity recognition (HAR)

| Item | Plan |
|---|---|
| Formulation | Multi-class classification; unit = one time window (2-3 s); label = activity of the recording it comes from |
| phyphox | "Acceleration with g" (or a multi-sensor experiment with accelerometer + gyroscope). Same experiment on every phone |
| Protocol | 5 subjects x 4-6 activities x 2-3 trials x 30-60 s; phone in front right trouser pocket, screen facing the body, top pointing down (fix it and write it down); 3 s still at start and end; file `s02/walk_01.zip` |
| Preprocessing | Trim first/last 3 s; resample to a common rate (phones differ: check `meta/device.csv` and the actual time deltas); optional low-pass ~15-20 Hz; window 2.56 s, 50% overlap, windows never cross recordings |
| Features | Per axis and on magnitude: mean, std, min, max, range, median, IQR, RMS, skew, kurtosis, zero/mean crossings, autocorrelation peak, dominant frequency and spectral energy; correlation between axes; gyroscope magnitude stats |
| Models | Dummy (most frequent), logistic regression (scaled), k-NN, random forest, (HistGradientBoosting); all inside a `Pipeline` |
| Validation | LeaveOneGroupOut over subject (5 folds = "does it work on a new person"); report mean ± std across folds; also show the leaky random window split once to quantify optimism |
| Metrics | Macro-F1, balanced accuracy, per-class recall, summed confusion matrix |

Top pitfalls
- Random train/test split of overlapping windows from the same recording: near-identical windows on both sides, inflated scores.
- Confounds: every "walk" recorded on one phone or by one person, so the model learns phone or person, not activity.
- Scaling or feature selection fitted on all data before CV.

Demo angle: show subject-wise vs random-split scores side by side, then the confusion matrix ("sit vs stand is hard because with the phone in the pocket the thigh angle is the only difference"), and one plot of raw magnitude per class.

## 2. Exercise recognition and repetition counting

| Item | Plan |
|---|---|
| Formulation | (a) classification of exercise type per window or per set; (b) repetition count per set (regression or peak counting, evaluated per recording) |
| phyphox | Accelerometer + gyroscope (multi-sensor experiment), phone held against the chest or in a front pocket; add an armband only if someone has one |
| Protocol | Exercises: squat, jumping jack, lunge, arm circles, rest. Each subject: 2 sets x 8-12 reps per exercise (vary the count between sets), a teammate counts aloud and writes the true count into the `true_count` column of the metadata; `s04/squat_01.zip` |
| Preprocessing | Band-pass ~0.3-3 Hz for counting (reps are slow); windows of 3-4 s for type classification |
| Features | Same as HAR plus dominant frequency (≈ rep rate) and vertical-axis range; counting: peaks on smoothed magnitude with `scipy.signal.find_peaks` (prominence and minimum distance tuned on training subjects only) |
| Models | Type: Dummy, logistic regression, random forest. Count: naive (mean count) vs peak counter vs regression on features |
| Validation | Group by subject; tune peak thresholds on 4 subjects, test on the 5th, rotate |
| Metrics | Macro-F1 for type; MAE in reps and % of sets counted exactly for counting |

Top pitfalls
- Tuning the peak threshold while looking at the test subject.
- True count not written down at recording time (no ground truth).
- Sets of the same exercise always recorded in the same order (fatigue confound).

Demo angle: overlay detected peaks on the signal for a held-out subject; show where counting fails (half reps, start/stop movements).

## 3. Air-gesture recognition (phone in hand)

| Item | Plan |
|---|---|
| Formulation | Multi-class classification; unit = one gesture recording (segment), not a window |
| phyphox | Accelerometer + gyroscope multi-sensor experiment; remote access from laptop to start/stop so the hand stays free (or use phyphox's timed run) |
| Protocol | 4-6 gestures (circle, shake, flick-left, flick-right, up-down, letter Z) + "no gesture"; each subject 10-15 repetitions per gesture, 2 s each, phone in right hand, screen up; one file per repetition or one file with a clap/pause marker; `s01/circle_07.zip` |
| Preprocessing | Segment (fixed length from start, or energy-threshold trim); resample each gesture to a fixed number of samples |
| Features | Per-axis summary stats, gyroscope integrals (net rotation), duration, energy; or the flattened resampled signal (for k-NN) |
| Models | Dummy, k-NN (with DTW only if time allows; plain Euclidean on resampled signal is fine), SVM (RBF), random forest |
| Validation | Leave-one-subject-out (new user) **and** within-subject grouped by session; compare the two |
| Metrics | Macro-F1, confusion matrix (which gestures are confused) |

Top pitfalls
- All repetitions of a gesture recorded back-to-back in one session, so CV learns session drift.
- Left-handed member doing gestures mirrored: a real effect, report it.
- Only reporting user-dependent accuracy as if it generalises to new users.

Demo angle: live prediction on a new gesture recorded during the demo by a teammate who was left out of training.

## 4. Analyse a dataset the instructors provide

| Item | Plan |
|---|---|
| Formulation | Read it off the statement; decide the unit of prediction and whether rows are independent |
| Data | Pooled class phyphox data, a public HAR dataset, or a tabular dataset |
| First steps | `shape`, dtypes, missing values, target distribution, duplicates, ID-like columns, time or subject columns, train/test files already split? |
| Preprocessing | Inside a `Pipeline` / `ColumnTransformer`: imputation, scaling, one-hot encoding |
| Models | Dummy, a linear model, a tree ensemble; tune with nested or held-out validation |
| Validation | If a test set is given, do not touch it until the end. If subjects/devices/time exist, group or time-split accordingly |
| Metrics | Match the cost of errors (imbalanced → macro-F1, PR-AUC; regression → MAE) |

Top pitfalls
- Target leakage via columns computed from the target or recorded after the event.
- Duplicate or near-duplicate rows across train and test.
- Tuning on the test set ("we picked the best of 20 models on test").

Demo angle: start from what the data can and cannot answer, show the baseline, then the one experiment that changed your mind. Template: notebook 01 (tabular) in [../notebooks/](../notebooks/).

## 5. Phone placement detection

| Item | Plan |
|---|---|
| Formulation | Multi-class classification of where the phone is (front pocket, back pocket, hand-reading, hand-swinging, backpack, desk); unit = window |
| phyphox | Accelerometer + gyroscope (+ light and proximity if available: pocket is dark) |
| Protocol | Each subject walks the same 30-40 s route for every placement, 2 trials; also a standing-still trial per placement; `s05/backpack_02.zip` |
| Features | HAR features + gravity direction (mean of each axis = orientation), light level |
| Models | Dummy, logistic regression, random forest |
| Validation | Group by subject; additionally hold out "standing" to see if it only works while walking |
| Metrics | Macro-F1, confusion matrix |

Top pitfalls
- Mean axis values encode how each person holds the phone, so the model may learn the person's habit.
- Light sensor confound: pocket recorded indoors, hand recorded near a window.
- Placement and activity confounded (desk only ever recorded while sitting).

Demo angle: feature importance shows orientation dominates; explain why that is physics, and when it would break (phone upside down).

## 6. Person identification from gait

| Item | Plan |
|---|---|
| Formulation | Multi-class classification (5 classes = 5 teammates) or verification (is this person X?); unit = window |
| phyphox | Accelerometer with g, phone in the same pocket for everyone |
| Protocol | Each subject walks 3-4 trials x 40 s, ideally on two different occasions or routes (session 1 and session 2); `s02/walk_03.zip`, record the session in metadata |
| Features | Step frequency, step-to-step regularity (autocorrelation), magnitude stats, spectral shape |
| Models | Dummy, k-NN, random forest, SVM |
| Validation | **Group by recording/session, never by window**: train on session 1, test on session 2 (the split here is across trials, not across people, because the person is the label) |
| Metrics | Accuracy and macro-F1 (balanced classes), confusion matrix |

Top pitfalls
- Windows of the same walk in train and test: identifies the recording, not the person.
- Different shoes, phones or pockets per person: model learns the device.
- Privacy: gait is biometric data; consent, anonymised IDs, no raw data shared outside the team.

Demo angle: show the drop from window-level random split to cross-session split, and discuss the privacy implication.

## 7. Unsupervised clustering of movement data

| Item | Plan |
|---|---|
| Formulation | Cluster windows without labels; evaluate against hidden or held-back labels only afterwards |
| Data | Unlabelled phyphox recordings (or labelled ones with the label removed) |
| Features | Standardised HAR features, then PCA (keep ~90-95% variance) for clustering and 2-D plots |
| Models | k-means (choose k with elbow + silhouette), agglomerative (Ward), DBSCAN for outliers, GaussianMixture |
| Validation | Internal: silhouette, Davies-Bouldin; external (if labels exist): adjusted Rand index, NMI, contingency table; stability across random seeds and subsets |
| Metrics | As above; no accuracy (cluster IDs are arbitrary) |

Top pitfalls
- Clustering unscaled features (magnetometer µT dominates m/s²).
- Picking k because it matches the number of known classes, then claiming the clusters "found" activities.
- Clusters that just separate subjects or phones.

Demo angle: PCA scatter coloured by cluster vs by true label vs by subject. Template: notebook 04 (unsupervised).

## 8. Step counting / walking speed or step length regression

| Item | Plan |
|---|---|
| Formulation | (a) step count per recording (signal processing, evaluated as regression); (b) walking speed (m/s) per recording from distance / time |
| phyphox | Accelerometer with g, phone in pocket or hand |
| Protocol | Mark a known straight distance (e.g. 20 m, measure it), each subject walks it slow / normal / fast, 2 trials each; one teammate counts steps aloud and times with a stopwatch; true step count into `true_count`, time and distance into `notes`; `s03/walk-fast_02.zip` |
| Features | Step count from peaks, cadence (dominant frequency), magnitude std, subject height (if consented) |
| Models | Baseline: mean speed; linear regression on cadence; random forest regressor |
| Validation | Leave-one-subject-out (small n: report every fold) |
| Metrics | MAE (m/s or steps), relative error |

Top pitfalls
- Very few samples (5 people x 6 trials = 30 rows); complex models overfit, report uncertainty.
- Using height from the same person in train and test is fine as a feature, but ground truth errors (bad stopwatch) dominate.
- Speed computed from GPS indoors: unreliable.

Demo angle: show the predicted-vs-true plot with the y = x line and the per-subject residuals.

## 9. Fall or sudden-event detection (anomaly detection)

| Item | Plan |
|---|---|
| Formulation | Binary classification (event vs normal) per window, heavily imbalanced; or novelty detection trained only on normal movement |
| phyphox | Accelerometer with g at the highest rate |
| Protocol | **No real falls.** Simulated events: dropping the phone onto a soft bag or mattress from 50 cm, sitting down hard on a chair, stumble-like stop; plus long normal recordings (walking, sitting); `s01/drop_04.zip`, `s01/normal_01.zip` |
| Features | Peak magnitude, free-fall dip (magnitude near 0), post-impact stillness, jerk |
| Models | Threshold rule baseline, logistic regression with class weights, random forest, IsolationForest / OneClassSVM for novelty |
| Validation | Group by subject; stratify events across folds |
| Metrics | Recall at fixed false alarms per hour, precision-recall curve, PR-AUC; not accuracy |

Top pitfalls
- Accuracy of 99% because 99% of windows are normal.
- Events always at the same position in the recording (model learns time).
- Safety: never ask anyone to actually fall.

Demo angle: explain the threshold choice in terms of false alarms per hour vs missed events.

## 10. Floor / elevator / stairs detection with the barometer

| Item | Plan |
|---|---|
| Formulation | Classification (elevator up / down / stairs up / down / flat) per window, or regression of floor change |
| phyphox | "Pressure" sensor (and the built-in "Elevator" experiment); check every phone has a barometer first |
| Protocol | Same building, elevator and stairs between two floors, 3 trials each per subject; `s02/elevator-up_01.zip` |
| Features | Pressure slope (hPa/s), total pressure change, acceleration std (stairs shake, elevator does not) |
| Models | Threshold rule, logistic regression, random forest |
| Validation | Group by subject and by phone (barometers have different offsets) |
| Metrics | Macro-F1; MAE in floors |

Top pitfalls
- Absolute pressure as a feature (weather drift and device offset); use differences.
- Phones without a barometer silently give no file.
- Only one elevator ride per class.

Demo angle: show the pressure curve and that ~0.12 hPa ≈ 1 m near sea level (standard atmosphere approximation).

## 11. Pendulum or spring physics regression

| Item | Plan |
|---|---|
| Formulation | Regression of pendulum length (or spring mass) from the measured period, or classification of length bins |
| phyphox | Built-in "Pendulum" or "Spring" experiment (gyroscope / accelerometer) |
| Protocol | Phone hung from a string at 4-5 measured lengths, 3 swings each; `s01/len-60cm_02.zip` |
| Features | Dominant frequency (FFT or autocorrelation), damping rate |
| Models | Physics baseline T = 2π√(L/g) vs linear regression on 1/f² vs random forest |
| Validation | Hold out whole lengths (interpolation test) and the extreme length (extrapolation test) |
| Metrics | MAE in cm |

Top pitfalls
- Random forest cannot extrapolate beyond training lengths.
- Large amplitude breaks the small-angle formula.
- Dropping a phone. Use a case and a soft surface.

Demo angle: "the physics model with one parameter beats the black box": a nice critical-thinking point.

## 12. Audio event classification with the microphone

| Item | Plan |
|---|---|
| Formulation | Classify short sounds (clap, snap, knock on desk, whistle, silence) per clip |
| phyphox | "Audio Spectrum" / "Audio Amplitude" (export spectra or amplitude), or the raw audio if the experiment exports it (check in the app) |
| Protocol | 20 clips per class per subject, 1-2 s; record in a quiet corner; `s03/clap_12.zip` |
| Features | Spectral centroid, bandwidth, band energies, peak frequency, RMS, zero crossings |
| Models | Dummy, logistic regression, random forest, k-NN |
| Validation | Group by subject and by phone (microphones differ) |
| Metrics | Macro-F1 |

Top pitfalls
- Background noise differs by recording time, model learns the noise.
- Recording teammates' speech without consent.
- Loudness as the only feature (distance to phone).

Demo angle: show a spectrogram per class and explain which band separates them.
