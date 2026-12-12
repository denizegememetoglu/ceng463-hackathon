# Cram sheet (night before, 2 pages)

Distilled from the [playbook](playbook.md), [ml-cheatsheet](ml-cheatsheet.md), [oral-defense-qa](oral-defense-qa.md), [pitfalls-checklist](pitfalls-checklist.md) and [../refs/key-takeaways.md](../refs/key-takeaways.md). Rules and dates: [hackathon-brief.md](hackathon-brief.md). Graders value method over accuracy, and any member may be asked about any part.

## 1. The pipeline in 8 steps (sensor case)

| # | Step (hackkit) | Default | One-line justification |
|---|---|---|---|
| 1 | Formulate | One sentence: input, target, task type, unit of prediction, metric | Decides the split, the metric and the baseline before any code |
| 2 | Collect + load (`io.load_recordings("data/raw", rate_hz=50)`) | `data/raw/<subject>/<label>_<trial>.zip`, phyphox "CSV (Comma, decimal point)", metadata row per file | One recording = one subject × label × trial, so subject and recording IDs travel with every row |
| 3 | Clean (`signal.trim`, optional `signal.filter_columns`) | Trim 1-2 s per end; optional Butterworth low-pass ~20 Hz, zero-phase, per recording | Ends contain phone handling; filters have no learned parameters and never cross recordings |
| 4 | Resample (inside `load_recordings`) | Linear interpolation to 50 Hz (sparse sensors such as light, proximity, GPS below 1 Hz are held at their last value, with a warning) | Phones differ (about 100-500 Hz, irregular); windows and FFT need a uniform grid; movement is mostly < 20 Hz, Nyquist at 50 Hz is 25 Hz |
| 5 | Window (`signal.sliding_windows`) | 2.56 s, 50% overlap, never across recordings | About two gait cycles; UCI HAR choice; Banos et al.: 1-2 s is usually enough |
| 6 | Features (`signal.add_magnitude`, `features.extract_features`) | Time + frequency stats per axis and magnitude | Physically explainable; magnitude is orientation-invariant |
| 7 | Validate + compare (`evaluate.compare_models`) | Group-wise CV by subject (`StratifiedGroupKFold`, or LOSO with < 5 subjects), Dummy + logistic regression + random forest on identical folds, all fitted steps in a `Pipeline` | Estimates performance on a new person; fair comparison |
| 8 | Tune, interpret, report (`evaluate.nested_cv(..., return_predictions=True)`, `oof_predict`, `permutation_importance_cv`) | Small grid in inner group CV; confusion matrix from out-of-fold predictions (of the tuned model: the ones `nested_cv` returns); per-subject scores; importance on held-out folds | Inner-loop tuning keeps the reported score unbiased; predictions of a model tuned on all data would be optimistic |

## 2. Ten must-know answers

1. **Why split by subject?** Windows from one person (and overlapping windows from one recording) are near-copies. Random splits measure memorisation; subject-wise CV measures generalisation to a new person, the real use case.
2. **How big is the leak?** On real UCI HAR our notebook 03 got macro-F1 0.983 with random K-fold vs 0.937 subject-wise. Dehghani et al. 2019: record-wise CV inflates F1 by about 10%, 16-21% with overlapping windows.
3. **Where is preprocessing fitted?** Imputer, scaler, selector, PCA and model are steps of one `Pipeline`, refitted on each training fold. Trimming, filtering and windowing are per recording and learn nothing.
4. **Why macro-F1?** Every class counts equally, so a weak class cannot hide behind easy ones. Majority baseline with k balanced classes: accuracy 1/k, macro-F1 2/(k(k+1)) (k = 5: 0.20 and 0.067).
5. **Nested CV?** The outer folds estimate performance, the inner folds (inside each outer training set) tune. `best_score_` of a search is optimistic (Varma and Simon 2006; Cawley and Talbot 2010). Groups must reach the inner search: `search.fit(X_tr, y_tr, groups=g_tr)` or metadata routing.
6. **Window and overlap?** 2.56 s covers about two gait cycles; overlap gives more training windows and is harmless only because all windows of a recording stay on one side of every split. Under subject-wise CV overlap gives no real gain (Dehghani 2019).
7. **With g vs without g, magnitude?** "With g" includes gravity (about 9.81 m/s² at rest), so it encodes posture; "without g" is sensor-fusion linear acceleration. Magnitude √(x²+y²+z²) does not depend on phone rotation.
8. **Is the comparison fair?** Same folds (one fixed CV object), same features, same metric, same tuning budget, Dummy on the same folds. A difference smaller than the fold-to-fold std is "no clear difference".
9. **Over- or underfitting?** Compare train vs validation (`return_train_score=True`, learning curve). A forest's train score near 1 is normal; what matters is validation level and spread. Both low = underfitting.
10. **AI use?** Allowed; we ran every snippet on small inputs and checked the docs. Example error: AI writes `LogisticRegression(C=..., penalty="l2")`, but in scikit-learn 1.10 `C` is deprecated (use `alpha = 1/C`) and `penalty` is removed (use `l1_ratio`).

Also be ready for: the loader low-passes fast sensors at 20 Hz (zero-phase Butterworth) before resampling to 50 Hz, so nothing above the 25 Hz Nyquist limit aliases ([oral-defense-qa.md](oral-defense-qa.md#c-preprocessing-and-signal-processing) C3), and limitations: 5 young subjects, one placement, few phone models, lab conditions.

---

## 3. Leakage and validation rules

- Decide the split from the data structure **before** modelling: people → group by subject; one person only → group by recording or session; time order → `TimeSeriesSplit(gap=...)`; truly independent rows → `StratifiedKFold`.
- No subject (or recording) in both train and test: assert it (`evaluate.assert_group_disjoint`). Always pass `groups=`; `cv=5` silently ignores groups.
- Nothing is `.fit()` on all data before CV: scaling, imputation, feature selection, PCA, encoders, oversampling all go inside the training folds.
- No identifier or label-derived features: subject, trial, file order, timestamp, recording ID.
- Tune only in inner folds; the reported number never chose anything. A held-out subject, if used, is evaluated once at the end.
- Same CV object (fixed `random_state` for shuffling splitters) for every model.
- A near-perfect score means "look for the leak first" (pitfalls checklist, section 1).
- Collection confounds count as leakage of a kind: label recorded on one phone, in one place or always last. Randomise order, balance phones, log metadata.

## 4. What to report

| Task | Report |
|---|---|
| Classification (default) | Macro-F1 mean ± std over folds (primary), balanced accuracy, accuracy, `classification_report`, confusion matrix normalised by true class, per-subject scores, Dummy on the same folds |
| Imbalanced or rare events | Add per-class recall, MCC, PR curve / average precision; never accuracy alone |
| Regression | MAE (primary, in the target's unit), RMSE, R²; `DummyRegressor(mean)`; predicted-vs-true plot |
| Counting | MAE in repetitions per recording and share of recordings within ±1; mean-count baseline |
| Clustering | Silhouette (+ Davies-Bouldin) to choose k; ARI/NMI only against labels kept aside; PCA plot coloured by cluster, label and subject |
| Always | Number of folds and what one test fold contains, seeds, library versions, every variant tried (not only the best) |

## 5. First 10 minutes

1. Download the statement and files from Teams; one person reads aloud; everyone listens.
2. Ask the instructors: deliverables, submission place and format, demo time and length, whether we must collect data, allowed data sources.
3. Write the problem statement cell: input, target, task type, unit of prediction, metric, deliverable.
4. Name the independent unit (person, recording, session, phone) that must never be split; write the CV scheme down.
5. Fix the metric and the baseline before any modelling.
6. Collection needed? Pick a card ([../practice/collection-cards.md](../practice/collection-cards.md)), fix labels, placement, experiment, timed run (3 s delay, fixed duration); pilot one recording during planning.
7. Given dataset? Shape, dtypes, missing values, duplicates, target distribution, ID or time columns, existing test split (do not touch it).
8. Lead opens the single shared notebook; roles as in the [playbook](playbook.md#roles). Checkpoints: T+60 data loaded, T+90 CV score + Dummy score, T+130 freeze, T+150 clean "Restart and run all".

## 6. Demo outline (about 5 minutes, everyone speaks)

1. Problem (0:30): task, target, unit of prediction, metric.
2. Data (0:45): sensor, rate, placement, subjects × labels × trials, class balance, one raw plot per class.
3. Method (1:00): trim, resample, windows, features, models, group-wise CV and why.
4. Results vs baseline (1:00): table Dummy vs models, mean ± std on identical folds; chosen model and why.
5. Error analysis (0:45): confusion matrix, which classes mix and the physical reason, one failure example.
6. Limitations (0:30): few subjects, one placement, few phones, lab conditions, what we did not test.
7. Next steps (0:30): more subjects and placements, orientation-invariant features, a held-out final test.

Q&A: answer what you know, say what you did not test, never guess a number.
