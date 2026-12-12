# Pre-demo pitfalls checklist (one page)

Mirrors the red flags in Section 6 of the [announcement](00-announcement.md). Run through it at T+150 ([playbook.md](playbook.md#before-the-demo-t150)). Every box should be ticked by code you can show, not by memory. Background: [ml-cheatsheet.md](ml-cheatsheet.md).

Variables below: `X, y, groups` (subject per window), `rec` (recording ID per window), `pipe` (full `Pipeline`), `cv` (one fixed splitter object). Make `groups` and `rec` NumPy arrays first (`groups = np.asarray(groups)`): `groups[tr]` on a pandas Series indexes by label, not by position, and silently checks the wrong rows after any filtering. `hackkit.evaluate.assert_group_disjoint(splits, groups)` does the first check for you.

## 1. Data leakage

- [ ] No group in both train and test.
  `for tr, te in cv.split(X, y, groups): assert not set(groups[tr]) & set(groups[te])`
- [ ] No recording split across folds (implied by subject groups; check if you group by something else).
  `assert not set(rec[tr]) & set(rec[te])`
- [ ] Every fitted step (imputer, scaler, selector, PCA, encoder) is inside `pipe`; nothing is `.fit()` on full `X` before CV.
  Search the notebook for `.fit(` and `.fit_transform(` outside the pipeline.
- [ ] No identifier or label-derived columns among features (subject, trial, file index, timestamp, recording ID).
  `print(X.columns.tolist())`
- [ ] Hyperparameters tuned in inner folds only; the reported score never guided a choice.
- [ ] No oversampling or augmentation before splitting.
- [ ] Sanity check: random `KFold` score vs group score. A big gap means group CV is necessary; a near-perfect group score still needs scrutiny.

## 2. Overfitting and underfitting

- [ ] Train vs validation compared.
  `cross_validate(pipe, X, y, groups=groups, cv=cv, return_train_score=True)`
- [ ] Learning curve or validation curve for the final model if time allows.
  `LearningCurveDisplay.from_estimator(pipe, X, y, groups=groups, cv=cv, scoring="f1_macro")`
- [ ] Gap explained (e.g. "forests fit training data almost perfectly; validation is stable across folds").
- [ ] Model clearly above the baseline; if not, you can say whether features or model capacity limit it.

## 3. Inappropriate validation

- [ ] Splitter matches the data structure: `GroupKFold` / `LeaveOneGroupOut` / `StratifiedGroupKFold` for subjects (hackkit's `make_cv` default is `StratifiedGroupKFold` for classification), `TimeSeriesSplit(gap=...)` for temporal order, `StratifiedKFold` only for truly independent rows.
- [ ] `groups=groups` actually passed (without it, `GroupKFold` raises an error, but `cv=5` silently uses non-group folds).
- [ ] Nested CV, or a held-out test set used once, for any tuned model. With groups in the inner search: `sklearn.set_config(enable_metadata_routing=True)` and `params={"groups": groups}`, or a manual outer loop.
- [ ] Number of folds and the size of each test fold stated.

## 4. Unfair model comparisons

- [ ] Same `cv` object (same folds, fixed `random_state`) for every model.
  `cv = GroupKFold(n_splits=5)` defined once and reused, or `hackkit.evaluate.compare_models` (it materialises the splits once and evaluates every model on exactly those splits). A shuffling splitter (`StratifiedGroupKFold(shuffle=True)`) needs a fixed `random_state` to give the same folds twice.
- [ ] Same features and preprocessing for all models (scaling where each model needs it is fine).
- [ ] Same tuning budget (all default, or same `n_iter` in `RandomizedSearchCV`).
- [ ] Dummy baseline included: `DummyClassifier(strategy="most_frequent")` / `DummyRegressor()`.

## 5. Misleading metrics

- [ ] Metric fixed before experiments and suited to the task (`scoring="f1_macro"` for multiclass; MAE/RMSE for regression).
- [ ] Mean ± std over folds, not the best fold.
  `s = r["test_score"]; print(f"{s.mean():.3f} ± {s.std():.3f}")`
- [ ] Confusion matrix shown, normalised by true class.
  `ConfusionMatrixDisplay.from_predictions(y, cross_val_predict(pipe, X, y, groups=groups, cv=cv), normalize="true")`
  For a tuned model, use the out-of-fold predictions from `hackkit.evaluate.nested_cv(..., return_predictions=True)` instead of predictions of a model tuned on all data.
- [ ] Per-class scores: `classification_report(y, y_pred, digits=3)`.
- [ ] Per-group scores (per subject) listed.
- [ ] No MAPE with targets near zero; no accuracy alone under imbalance.

## 6. Experimental bias

- [ ] Design table checked: `pd.crosstab(md.subject, md.label)` shows every subject did every label (`md = pd.read_csv("data/raw/metadata.csv")`; the window `meta` from `sliding_windows` gives the same table in windows).
- [ ] Phones, places and order not confounded with labels: `pd.crosstab(md.phone_model, md.label)`.
- [ ] Exclusions follow a written rule and are reported (count dropped recordings).
- [ ] All tried variants listed, not only the best one.

## 7. Unsupported conclusions

- [ ] Every claim maps to a number or figure in the notebook.
- [ ] Differences smaller than the fold std are called "no clear difference".
- [ ] Scope stated: these subjects, this placement, these phones, lab conditions.
- [ ] Importance is described as "the model uses", not "causes".
- [ ] Limitations slide present.

## 8. Lack of reproducibility

- [ ] "Restart kernel and run all" passes and reproduces the slide numbers.
- [ ] Seeds fixed: `random_state=` in splitters (if shuffling), models and searches.
- [ ] Versions printed: `import sklearn; sklearn.show_versions()`.
- [ ] Deterministic file order: `sorted(Path("data/raw").glob("*/*.zip"))`.
- [ ] Constants (trim, rate, window, overlap) defined once at the top.
- [ ] Raw data and `data/raw/metadata.csv` saved with the submission (if allowed); relative paths only.
