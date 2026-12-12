# ML cheat sheet (Section 10 topics)

Compact reference for every topic in Section 10 of the [announcement](00-announcement.md), with scikit-learn names. Checked against the installed **scikit-learn 1.10.0** (`uv run python -c "import sklearn; print(sklearn.__version__)"`). Version notes that differ from older tutorials are marked **1.10**. Practice questions: [oral-defense-qa.md](oral-defense-qa.md). Pre-demo check: [pitfalls-checklist.md](pitfalls-checklist.md). Literature: [../refs/key-takeaways.md](../refs/key-takeaways.md).

Contents: [1 Learning types](#1-learning-types) · [2 EDA](#2-exploratory-data-analysis) · [3 Cleaning, missing data, outliers](#3-cleaning-missing-data-outliers) · [4 Scaling](#4-scaling) · [5 Features](#5-feature-extraction-engineering-selection) · [6 Dimensionality reduction](#6-dimensionality-reduction) · [7 Splits and CV](#7-trainvalidationtest-and-cross-validation) · [8 Model selection](#8-model-selection-and-hyperparameter-search) · [9 Regularisation](#9-regularisation) · [10 Bias-variance](#10-bias-variance-over--and-underfitting) · [11 Metrics](#11-metrics) · [12 Ensembles](#12-ensembles) · [13 Interpretation](#13-interpretation) · [14 Leakage](#14-data-leakage) · [15 Experimental bias](#15-experimental-bias) · [16 Comparing models](#16-statistical-comparison-of-models) · [17 Reproducibility](#17-reproducibility) · [18 Visualisation](#18-scientific-visualisation) · [19 Sensor pipeline](#19-sensor-data-pipeline-in-one-table)

## 1. Learning types

| Type | Data | Goal | Typical scikit-learn estimators |
|---|---|---|---|
| Supervised: classification | X with discrete labels y | Predict a class | `LogisticRegression`, `KNeighborsClassifier`, `SVC`, `DecisionTreeClassifier`, `RandomForestClassifier`, `HistGradientBoostingClassifier` |
| Supervised: regression | X with continuous y | Predict a number | `LinearRegression`, `Ridge`, `Lasso`, `ElasticNet`, `SVR`, `RandomForestRegressor`, `HistGradientBoostingRegressor` |
| Unsupervised: clustering | X only | Find groups | `KMeans`, `AgglomerativeClustering`, `DBSCAN`, `HDBSCAN`, `GaussianMixture` |
| Unsupervised: dimensionality reduction | X only | Compress or visualise | `PCA`, `TruncatedSVD`, `TSNE` |
| Unsupervised: anomaly detection | X only | Find unusual points | `IsolationForest`, `LocalOutlierFactor`, `OneClassSVM` |

- Baselines: `DummyClassifier(strategy="most_frequent" | "stratified" | "prior")`, `DummyRegressor(strategy="mean" | "median")`. Always report one.
- Counting tasks (e.g. repetitions) can be solved as regression, as classification per window plus counting, or with signal processing (`scipy.signal.find_peaks`). State which and why.
- Clustering has no ground truth at fit time; if labels exist, use them only to evaluate (ARI/NMI), never to tune on the same data you report.

## 2. Exploratory data analysis

| Check | Code |
|---|---|
| Shape, types, memory | `df.shape`, `df.dtypes`, `df.info()` |
| Summary statistics | `df.describe()` |
| Missing values | `df.isna().sum()` |
| Duplicates | `df.duplicated().sum()` |
| Class balance | `df["label"].value_counts(normalize=True)` |
| Design balance | `pd.crosstab(df.subject, df.label)` |
| Distributions | `sns.histplot`, `sns.boxplot(x="label", y=feat)` |
| Correlations | `sns.heatmap(df.corr(numeric_only=True))` |
| Sensor signals | plot raw x/y/z and magnitude per class; check duration and rate per recording (`1/np.median(np.diff(t))`); spectrum with `scipy.signal.welch` |

EDA on the training part only if you derive decisions from it that affect the model (e.g. which features to keep). Looking at overall class balance and data quality is fine.

## 3. Cleaning, missing data, outliers

**Cleaning**: fix dtypes and units, unify label spelling, remove exact duplicates (and check for duplicates across train and test), drop impossible values with a documented rule, sort by time within each recording.

**Missing data**

| Mechanism | Meaning | Implication |
|---|---|---|
| MCAR | Missing completely at random | Dropping rows loses data but does not bias |
| MAR | Depends on observed variables | Imputation conditioned on other features works |
| MNAR | Depends on the missing value itself | No imputation is unbiased; add a missing indicator and discuss |

| Tool | Notes |
|---|---|
| `SimpleImputer(strategy="mean" \| "median" \| "most_frequent" \| "constant", add_indicator=True)` | Median is robust to outliers |
| `KNNImputer` | Needs scaled features |
| `IterativeImputer` | **1.10**: stable, import directly from `sklearn.impute` (the `enable_iterative_imputer` import is no longer needed) |
| `HistGradientBoosting*` | Handles NaN natively |
| Time series | Interpolate inside each recording (`df.interpolate()`), never across recordings |

**Impute inside the pipeline**: `make_pipeline(SimpleImputer(), StandardScaler(), model)`. The imputer learns its statistics on each training fold only. Imputing the whole dataset before CV leaks test statistics.

**Outliers**: detect with the IQR rule (outside Q1 − 1.5·IQR, Q3 + 1.5·IQR), z-scores, `IsolationForest`, `LocalOutlierFactor`. Decide by domain: sensor glitch → remove or clip; real extreme behaviour → keep. Never remove outliers from the test set based on the test labels. `RobustScaler` and tree models reduce their influence without deleting data.

## 4. Scaling

| Scaler | Transform | Use |
|---|---|---|
| `StandardScaler` | (x − mean) / std per feature | Default for linear models, SVM, kNN, PCA |
| `MinMaxScaler` | to [0, 1] | Bounded inputs; sensitive to outliers |
| `RobustScaler` | (x − median) / IQR | Outliers present |
| `MaxAbsScaler` | x / max\|x\| | Sparse data |
| `PowerTransformer`, `QuantileTransformer` | make distributions Gaussian-like/uniform | Skewed features |
| `Normalizer` | scales each **row** to unit norm | Not a feature scaler; often misused |

| Needs scaling | Why |
|---|---|
| kNN, k-means, SVM (RBF), DBSCAN | Distances are dominated by large-scale features |
| Regularised linear/logistic regression | The penalty treats all coefficients equally, so it depends on feature scale; solvers converge faster |
| PCA | Maximises variance, so large-unit features dominate |
| Neural networks | Gradient optimisation conditioning |
| **Does not need**: decision trees, random forest, extra trees, gradient boosting, LightGBM | Splits are threshold-based and invariant to monotone transforms |

Fit the scaler on training data only: put it in the `Pipeline`.

## 5. Feature extraction, engineering, selection

**Extraction (sensor windows)**: per axis and magnitude: mean, std, min, max, range, median, IQR, RMS, skewness, kurtosis (`scipy.stats`), zero-crossing or mean-crossing rate, number of peaks (`scipy.signal.find_peaks`), autocorrelation at lags (periodicity), correlation between axes, signal magnitude area; frequency domain: dominant frequency, spectral energy in bands, spectral entropy (`np.fft.rfft`, `scipy.signal.welch`). Our toolkit: `hackkit.features`.

**Engineering**: ratios, differences, interactions (`PolynomialFeatures`), log transforms, encodings (`OneHotEncoder`, `OrdinalEncoder`, `TargetEncoder` which uses internal cross-fitting), date parts. Every engineered feature needs a reason.

**Selection**

| Family | Idea | scikit-learn | Caveat |
|---|---|---|---|
| Filter | Score each feature independently of the model | `VarianceThreshold`, `SelectKBest` / `SelectPercentile` with `f_classif`, `f_regression`, `mutual_info_classif`, `mutual_info_regression`, `chi2` (non-negative features only) | Ignores interactions and redundancy |
| Wrapper | Search subsets by model performance | `RFE`, `RFECV`, `SequentialFeatureSelector` | Expensive; overfits the selection if not nested |
| Embedded | Selection happens during training | `SelectFromModel` with L1 models (`Lasso`, `LogisticRegression(l1_ratio=1)`) or tree importances | Importances depend on the model |

Selection is a fitted step: put it in the pipeline so it runs inside each training fold. Selecting on all data and then cross-validating is leakage (a classic result: it can produce good CV scores on pure noise).

## 6. Dimensionality reduction

| Method | Type | Use | Notes |
|---|---|---|---|
| `PCA(n_components=0.95)` | Linear, unsupervised | Compress correlated features, decorrelate, speed up | Fit on training data only (inside the pipeline); scale first; components are hard to interpret |
| `TruncatedSVD` | Linear | Sparse data | No centering |
| `LinearDiscriminantAnalysis` | Linear, supervised | At most n_classes − 1 components maximising class separation | Uses labels, so fit inside CV only |
| `TSNE` | Non-linear | **Visualisation only** | Has no `transform` for new data, distances and cluster sizes in the plot are not meaningful, results depend on `perplexity` and seed |

## 7. Train/validation/test and cross-validation

- **Training set**: fit parameters. **Validation set / inner CV**: choose models and hyperparameters. **Test set**: estimate final performance once; never used for any decision.
- With small data, replace the fixed validation set by cross-validation on the training part, and keep a group-wise held-out test set if the data allow (e.g. one or two subjects), or report nested CV.
- Splits must respect the dependence structure: all windows of a recording, and usually all recordings of a subject, go to the same side.

| Splitter | When | Notes |
|---|---|---|
| `KFold(n_splits, shuffle=True, random_state)` | i.i.d. rows, regression | Shuffle unless order matters |
| `StratifiedKFold` | i.i.d. rows, classification | Keeps class proportions per fold; default for classifiers when `cv=int` |
| `GroupKFold` | Rows grouped (subject, recording, session) | No group appears in both train and test. **1.10**: has `shuffle` and `random_state` |
| `StratifiedGroupKFold` | Groups and imbalanced classes | Best effort stratification under the group constraint |
| `LeaveOneGroupOut` | Few groups (e.g. 5 subjects) | "Leave-one-subject-out" (LOSO); one score per subject, high variance, honest for new people |
| `GroupShuffleSplit` | Single group-wise train/test split | Use to carve out a held-out test set |
| `TimeSeriesSplit(n_splits, gap, test_size)` | Temporal order, forecasting | Train on the past, test on the future; `gap` removes samples between train and test to avoid overlap leakage |
| `RepeatedStratifiedKFold` | Small i.i.d. data | Repeats reduce variance of the estimate |

Pass groups explicitly: `cross_validate(pipe, X, y, groups=groups, cv=GroupKFold(5), scoring="f1_macro")`. `train_test_split(..., stratify=y)` is not group-aware. `hackkit.evaluate.make_cv` picks `StratifiedGroupKFold(5, shuffle=True, random_state=42)` for classification and `GroupKFold(5)` for regression when groups are given, and `LeaveOneGroupOut` when there are fewer groups than folds.

## 8. Model selection and hyperparameter search

| Tool | Idea |
|---|---|
| `GridSearchCV(pipe, param_grid, cv=..., scoring=...)` | Every combination; cost is the product of the grid sizes, so it grows exponentially with the number of hyperparameters |
| `RandomizedSearchCV(pipe, param_distributions, n_iter=...)` | Random samples; better use of budget when few parameters matter (use `scipy.stats.loguniform` for C/alpha/learning rate) |
| `HalvingGridSearchCV`, `HalvingRandomSearchCV` | Successive halving: many candidates on few resources, keep the best fraction, increase resources. **1.10**: still experimental, requires `from sklearn.experimental import enable_halving_search_cv` first |
| `validation_curve` | Score vs one hyperparameter (train and validation) |

- Parameter names in a pipeline: `step__param`. With `sklearn.pipeline.make_pipeline` the step name is the lower-cased class name (`{"logisticregression__alpha": [0.01, 0.1, 1]}`); `hackkit.models` names the final step `model`, so its grids use `model__alpha`, `model__max_depth`, etc.
- **Optimistic bias**: `best_score_` of a search is biased upward because the same folds selected the model (Cawley and Talbot 2010). Report a score the search never saw: a held-out test set or **nested CV** (outer loop estimates performance, inner loop tunes).
- Nested CV with groups (verified on 1.10): plain `cross_validate(GridSearchCV(..., cv=GroupKFold(4)), X, y, groups=g, cv=LeaveOneGroupOut())` **fails**, because `groups` reaches only the outer splitter. Either enable metadata routing:

```python
sklearn.set_config(enable_metadata_routing=True)
inner = GridSearchCV(pipe, grid, cv=GroupKFold(4), scoring="f1_macro")
cross_validate(inner, X, y, cv=LeaveOneGroupOut(), params={"groups": g}, scoring="f1_macro")
```

or write the outer loop by hand and call `inner.fit(X_tr, y_tr, groups=g_tr)`.

## 9. Regularisation

| Penalty | Term added to the loss | Effect | scikit-learn |
|---|---|---|---|
| L2 (ridge) | α·Σw² | Shrinks all weights, handles collinearity, keeps all features | `Ridge(alpha)`, `LogisticRegression(alpha, l1_ratio=0)` |
| L1 (lasso) | α·Σ\|w\| | Drives some weights to exactly zero (feature selection) | `Lasso(alpha)`, `LogisticRegression(alpha, l1_ratio=1)` |
| Elastic net | α·(ρ·Σ\|w\| + (1−ρ)/2·Σw²) | Sparse but stable with correlated features | `ElasticNet(alpha, l1_ratio)`, `LogisticRegression(alpha, l1_ratio=ρ)` |

- **C is the inverse of regularisation strength** (`SVC(C)`, `LinearSVC(C)`, older `LogisticRegression(C)`): small C = strong regularisation = simpler model.
- **1.10 change for `LogisticRegression`**: `C` is deprecated (removed in 1.14) in favour of `alpha`, with `alpha = 1/C`; larger `alpha` = stronger regularisation. The `penalty` argument is gone; use `l1_ratio` (0 = L2, 1 = L1). `LogisticRegressionCV` uses `alphas` and `l1_ratios`. Tutorials using `C=` and `penalty=` still run with a warning or must be translated, so check `help(LogisticRegression)`.
- Other regularisers: tree depth, `min_samples_leaf`, `max_features`; boosting `learning_rate`, `l2_regularization`, early stopping; dropout and weight decay in neural nets; data augmentation; fewer features.
- **1.10**: `SVC(probability=True)` is deprecated (since 1.9, removed in 1.11); use `CalibratedClassifierCV(SVC(), ensemble=False)` for probabilities (this is the replacement the warning itself suggests).

## 10. Bias-variance, over- and underfitting

For squared loss: expected test error = bias² + variance + irreducible noise.

| | Underfitting (high bias) | Overfitting (high variance) |
|---|---|---|
| Symptom | Train and validation scores both poor and close | Train score much higher than validation score; large fold-to-fold spread |
| Cause | Model too simple, weak features, too much regularisation | Model too complex for the data size, too little regularisation, many features relative to samples (or subjects) |
| Fix | More expressive model, better features, less regularisation | More data/subjects, regularisation, simpler model, fewer features, ensembling (bagging) |

Diagnose with:
- `cross_validate(..., return_train_score=True)`: compare train vs test score per fold.
- `learning_curve(est, X, y, groups=g, cv=GroupKFold(5), train_sizes=np.linspace(0.1, 1, 5), shuffle=True, random_state=0)` (shuffle, or the smallest training sizes may contain only some subjects or classes) (plot with `LearningCurveDisplay.from_estimator`): if the validation curve is still rising, more data helps; if both curves plateau low, the model or features are too weak.
- `validation_curve(est, X, y, param_name="...", param_range=..., groups=g, cv=...)` (or `ValidationCurveDisplay`): the sweet spot is where validation peaks before the train-validation gap widens.

## 11. Metrics

**Classification** (binary notation: TP, FP, TN, FN; for multiclass computed per class one-vs-rest)

| Metric | Formula | Use | scikit-learn |
|---|---|---|---|
| Accuracy | (TP+TN)/N | Balanced classes, equal error costs | `accuracy_score` |
| Precision | TP/(TP+FP) | Cost of false alarms | `precision_score` |
| Recall (sensitivity, TPR) | TP/(TP+FN) | Cost of misses | `recall_score` |
| F1 | 2·P·R/(P+R) | Balance of P and R | `f1_score` |
| Balanced accuracy | mean of per-class recall | Imbalance; chance level = 1/k | `balanced_accuracy_score` |
| MCC | (TP·TN − FP·FN)/√((TP+FP)(TP+FN)(TN+FP)(TN+FN)) | Single robust number in [−1, 1]; 0 = chance; has a multiclass generalisation | `matthews_corrcoef` |
| ROC-AUC | Area under TPR vs FPR; P(score of random positive > random negative) | Ranking quality, threshold-free; can look good under heavy imbalance | `roc_auc_score` (multiclass needs `multi_class="ovr"` or `"ovo"` and probabilities) |
| PR-AUC (average precision) | Area under precision vs recall | Rare positive class; chance level = prevalence | `average_precision_score` |
| Log loss | −(1/N)·Σᵢ Σₖ yᵢₖ·log pᵢₖ | Quality of probabilities; punishes confident errors | `log_loss` |
| Confusion matrix | counts of true vs predicted | Which classes are confused | `confusion_matrix`, `ConfusionMatrixDisplay.from_predictions(y, yhat, normalize="true")` |

**Averaging** for multiclass `precision/recall/f1_score(average=...)`:
- `macro`: unweighted mean over classes; every class counts equally (good for imbalance, our default `scoring="f1_macro"`).
- `weighted`: mean weighted by class support; dominated by large classes.
- `micro`: pool TP/FP/FN over classes; for single-label multiclass, micro-F1 = accuracy.
- `classification_report(y, yhat, digits=3)` prints all three.

**Regression**

| Metric | Formula | Notes | scikit-learn |
|---|---|---|---|
| MAE | mean \|y − ŷ\| | Same unit as y; robust to outliers | `mean_absolute_error` |
| MSE | mean (y − ŷ)² | Penalises large errors | `mean_squared_error` |
| RMSE | √MSE | Same unit as y | `root_mean_squared_error` (the old `squared=False` argument no longer exists) |
| R² | 1 − SS_res/SS_tot | 1 = perfect, 0 = as good as predicting the mean of the evaluated data, negative = worse than that. A `DummyRegressor` fitted on other folds usually scores slightly below 0 on group-wise test folds | `r2_score` |
| MAPE | mean \|y − ŷ\|/\|y\| | Undefined or exploding near y = 0, asymmetric (punishes over-prediction more), scale-free; scikit-learn returns a fraction (0.1 = 10%) | `mean_absolute_percentage_error` |

**Clustering**

| Metric | Needs labels | Range | Notes | scikit-learn |
|---|---|---|---|---|
| Silhouette | no | [−1, 1] | s = (b − a)/max(a, b), a = mean intra-cluster distance, b = mean distance to nearest other cluster; favours convex clusters | `silhouette_score` |
| Davies-Bouldin, Calinski-Harabasz | no | lower / higher is better | | `davies_bouldin_score`, `calinski_harabasz_score` |
| ARI | yes | ≈0 random, 1 perfect (can be negative) | Rand index adjusted for chance | `adjusted_rand_score` |
| NMI | yes | [0, 1] | Not chance-adjusted (use `adjusted_mutual_info_score` for that) | `normalized_mutual_info_score` |

Metric rules: choose the metric before experimenting, match it to the task and class balance, always show the baseline's score on the same metric, report mean ± std over folds, and add the confusion matrix.

## 12. Ensembles

| Method | Idea | Reduces | scikit-learn |
|---|---|---|---|
| Bagging | Train copies on bootstrap samples, average | Variance | `BaggingClassifier/Regressor` |
| Random forest | Bagging of trees + random feature subset at each split (`max_features="sqrt"` default for classifiers) | Variance | `RandomForestClassifier/Regressor` (`oob_score=True` gives an out-of-bag estimate, which is not group-aware) |
| Extra trees | Random split thresholds, no bootstrap by default | Variance (more) | `ExtraTreesClassifier/Regressor` |
| AdaBoost | Sequential weak learners; reweight misclassified samples | Bias | `AdaBoostClassifier/Regressor` |
| Gradient boosting | Sequentially fit trees to the negative gradient of the loss (residuals for squared loss), shrink by `learning_rate` | Bias (variance via shrinkage, subsampling) | `GradientBoostingClassifier/Regressor` |
| Histogram gradient boosting | Bins features (`max_bins=255`), much faster, native NaN and categorical support | as above | `HistGradientBoostingClassifier/Regressor`. `early_stopping="auto"` turns on for > 10 000 samples and uses a random internal validation split (not group-aware) |
| LightGBM | Histogram boosting with leaf-wise growth (`num_leaves`), fast | as above | `lightgbm.LGBMClassifier` (installed here, scikit-learn compatible API) |
| Voting | Average predictions (`voting="hard"` majority, `"soft"` mean probabilities) | Variance | `VotingClassifier/Regressor` |
| Stacking | Meta-model trained on out-of-fold predictions of base models | Both | `StackingClassifier/Regressor`. Its internal `cv` cannot receive groups in 1.10 (`fit(X, y, groups=g)` raises an error even with metadata routing), so its out-of-fold predictions come from non-group folds; the outer evaluation can still be group-wise |

Ensembles are only a fair win if the single models were tuned with the same effort and evaluated on the same folds.

## 13. Interpretation

| Tool | What it measures | Caveats | scikit-learn |
|---|---|---|---|
| Coefficients (linear models) | Effect per unit of a (scaled) feature | Only comparable after scaling; unstable with collinearity | `model.coef_` |
| Impurity importance (MDI) | Total impurity decrease from splits on a feature, on training data | Biased toward continuous/high-cardinality features; reflects training fit, not generalisation | `feature_importances_` |
| Permutation importance | Score drop when a feature is shuffled, on held-out data | Model-agnostic; correlated features share importance and can look unimportant; expensive | `sklearn.inspection.permutation_importance` |
| PDP | Average prediction as one feature varies | Hides heterogeneity; unrealistic combinations under correlation | `PartialDependenceDisplay.from_estimator(est, X, [f])` |
| ICE | One curve per sample | Shows heterogeneity | `kind="individual"` or `"both"` |
| SHAP | Shapley values: additive attribution of one prediction to features, fairly averaged over feature coalitions; local and global | Not in scikit-learn; the `shap` package is **not** installed here (do not install during the event); explanations describe the model, not causality | n/a |

Interpretation shows what the model uses, not what causes the outcome.

## 14. Data leakage

Leakage = information that would not be available at prediction time influences training or model selection, so the reported score is optimistic. Taxonomy in Kapoor and Narayanan (2022), see [../refs/key-takeaways.md](../refs/key-takeaways.md).

| Type | Concrete example | Prevention |
|---|---|---|
| Preprocessing on all data | `StandardScaler().fit(X)` or imputation before the split | Every fitted step inside `Pipeline`, evaluated with CV |
| Feature selection on all data | `SelectKBest` on the full dataset, then CV | Selector inside the pipeline |
| Overlapping windows across splits | 50%-overlap windows of one recording, randomly split: neighbouring windows share half their samples | Split by recording or subject (`GroupKFold`) before or regardless of windowing |
| Same subject in train and test | Random K-fold over windows: model learns the person's gait, not the activity | `GroupKFold` / `LeaveOneGroupOut` by subject |
| Temporal leakage | Shuffled K-fold on a time series, rolling features using future values, centered filters across the split | `TimeSeriesSplit` with `gap`; causal features |
| Target leakage | A feature derived from the label: recording ID, file order, trial timestamp, a column computed after the outcome | Drop identifiers; ask "would I have this at prediction time?" |
| Tuning on the test set | Picking the model with the best test score | Inner CV for selection; test used once |
| Duplicates | Same rows in train and test | Deduplicate before splitting; check across splits |
| Resampling before the split | Oversampling (SMOTE or copies) on all data → copies in the test fold | Resample only training folds (or use `class_weight="balanced"`) |
| Confounded collection | All "run" recorded on one phone, "walk" on another: model learns the phone | Balance phones and conditions across labels |

## 15. Experimental bias

| Bias | Example | Mitigation |
|---|---|---|
| Selection bias | Only 5 young healthy students as subjects | State it as a limitation; claim results only for this population |
| Protocol / confounding | Each activity recorded in a different place, time or phone | Randomise or balance conditions across labels; record metadata |
| Order effects | Always "jump" last, when tired | Vary or randomise activity order |
| Labelling bias | Labels set by recording name, but subject stopped early | Trim, inspect plots, log incidents |
| Researcher degrees of freedom | Trying many features/models/seeds and reporting the best | Fix the protocol early, report all tried variants, use nested CV or a held-out test |
| Unfair comparison | Tuned favourite model vs default competitor | Same folds, features and tuning budget |
| Evaluation on easy cases | Removing "hard" recordings from the test set | Pre-defined exclusion rules applied blindly |

## 16. Statistical comparison of models

- Compare on **identical folds** (same CV object, `random_state`), then look at per-fold differences, not just two means.
- Report mean ± standard deviation over folds and per-group (per-subject) scores. With LOSO on 5 subjects you have only 5 scores: say so.
- Is it better than chance? `permutation_test_score(est, X, y, groups=g, cv=...)` gives a p-value against shuffled labels (pass groups so permutations happen within the same structure).
- Two models, CV folds: fold scores are not independent (overlapping training sets), so a naive paired t-test is too optimistic. Options: corrected resampled t-test (Nadeau and Bengio), 5×2 CV paired t-test (Dietterich), or Wilcoxon signed-rank on per-fold or per-subject differences (`scipy.stats.wilcoxon`), with the honest caveat that few folds give low power.
- Two models, one test set: McNemar's test on the disagreement counts.
- Many models over many datasets: Friedman test + Nemenyi post-hoc (Demšar 2006, [../refs/](../refs/README.md)).
- Practical significance: a gain smaller than the fold-to-fold standard deviation is not a convincing improvement. Bootstrap confidence intervals over test predictions (or over groups) are a simple alternative.

## 17. Reproducibility

- `random_state=42` (any fixed value) for splitters, models and searches; one CV object reused for all comparisons.
- Print versions in the first cell: `sklearn.show_versions()` or `print(np.__version__, pd.__version__, sklearn.__version__)`.
- Deterministic file order: `sorted(Path("data/raw").glob("*/*.zip"))`.
- Relative paths, no manual steps, no hidden state: "Restart kernel and run all" must reproduce the numbers.
- Keep raw data read-only; derived data generated by code; metadata sheet saved with the data.
- Parameters (window length, overlap, trim, rate) as named constants at the top.
- Environment pinned (`uv.lock` in this repo). Record which parts were AI-assisted if asked.

## 18. Scientific visualisation

| Rule | Practice |
|---|---|
| Label everything | Axis names with units (`Acceleration (m/s²)`, `Time (s)`), legend, informative title |
| Show uncertainty | Error bars = std over folds (say which), or box/strip plots of fold scores |
| Show the baseline | Horizontal line or bar for the Dummy score |
| Confusion matrix | Normalised by true class (`normalize="true"`) with counts available; class order fixed |
| Comparable axes | Same y-limits when comparing models; bar charts start at 0 |
| Distributions, not only means | `sns.boxplot`, `sns.violinplot`, per-class signal overlays |
| Accessibility | Colour-blind safe palette (`sns.set_palette("colorblind")`), do not encode information only by colour |
| One message per figure | Caption states the finding in one sentence |

## 19. Sensor data pipeline in one table

| Step | Choice to justify | Typical default |
|---|---|---|
| Load | Parse subject/label/trial from path | `hackkit.io.load_recordings` |
| Trim | Remove handling at both ends | 1-2 s |
| Resample | Common rate across phones | 50 Hz (interpolate onto uniform grid). `hackkit.io.load_recordings` first low-passes fast sensors at their native rate (zero-phase Butterworth, cutoff 0.4 × rate_hz = 20 Hz), then interpolates onto the uniform grid, so nothing above the 25 Hz Nyquist limit aliases (`antialias_filter=False` turns it off). Sensors below 1 Hz (light, proximity, GPS) are held at their last value instead |
| Filter | Remove noise / separate gravity | Butterworth low-pass ~20 Hz (`scipy.signal.butter`, zero-phase `filtfilt`); gravity = low-pass < ~0.3 Hz |
| Window | Length and overlap | 2-3 s windows, 50% overlap (Banos et al. 2014 in [../refs/](../refs/README.md) found short windows of about 1-2 s often sufficient for activity recognition; tune if time allows) |
| Features | Time and frequency, axes + magnitude | `hackkit.features` |
| Groups | Recording and subject IDs carried with every window | `groups = subject` |
| Validate | Group-wise CV + Dummy baseline | `hackkit.evaluate.compare_models`, `GroupKFold` or `LeaveOneGroupOut` |
| Report | Macro-F1 mean ± std, confusion matrix, per-subject scores | |
