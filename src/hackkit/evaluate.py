"""Honest evaluation: group-wise cross-validation, fair model comparison, leakage demo.

Key rule: windows from the same recording (or the same person) are strongly correlated.
If some of them are in training and some in test, the score measures memorisation of that
person, not generalisation to a new person. So every split here keeps groups disjoint.
"""
from __future__ import annotations

import os
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import classification_report, confusion_matrix, get_scorer
from sklearn.model_selection import (GridSearchCV, GroupKFold, KFold, LeaveOneGroupOut, StratifiedGroupKFold,
                                     StratifiedKFold, cross_val_predict, cross_validate)

from .models import get_models

CLASSIFICATION_SCORING = {"f1_macro": "f1_macro", "balanced_accuracy": "balanced_accuracy", "accuracy": "accuracy"}
REGRESSION_SCORING = {"mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error", "r2": "r2"}

# Parallel workers for cross-validation and grid search when a function gets n_jobs=None.
# -1 = all CPU cores. On a shared or hot machine set the environment variable HACKKIT_N_JOBS=2
# before starting Python/Jupyter, or assign hackkit.evaluate.N_JOBS = 2 in the notebook.
N_JOBS = int(os.environ.get("HACKKIT_N_JOBS", "-1"))


def _jobs(n_jobs):
    return N_JOBS if n_jobs is None else n_jobs


def scoring_for(task: str) -> dict[str, str]:
    return CLASSIFICATION_SCORING if task == "classification" else REGRESSION_SCORING


def primary_metric(task: str) -> str:
    """Macro-F1 treats every class equally (robust to imbalance); MAE is in the target's own unit."""
    return "f1_macro" if task == "classification" else "neg_mean_absolute_error"


def _take(data, idx):
    """Row selection that works for numpy arrays and pandas objects."""
    return data.iloc[idx] if hasattr(data, "iloc") else data[idx]


def make_cv(task: str, groups=None, n_splits: int = 5, random_state: int = 42):
    """Pick the splitter.

    - groups given, classification: StratifiedGroupKFold (groups disjoint, class balance kept)
    - groups given, regression: GroupKFold
    - fewer groups than n_splits: LeaveOneGroupOut (each group is the test set once)
    - no groups: (Stratified)KFold with shuffling, ONLY valid if rows are independent samples
    """
    if groups is None:
        warnings.warn("No groups given: rows are assumed independent. Wrong for windows of recordings!")
        if task == "classification":
            return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        return KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    n_groups = len(np.unique(groups))
    if n_groups < n_splits:
        return LeaveOneGroupOut()
    if task == "classification":
        return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    return GroupKFold(n_splits=n_splits)


def get_splits(cv, X, y, groups=None) -> list[tuple[np.ndarray, np.ndarray]]:
    """Materialise the folds once so that every model is evaluated on exactly the same splits."""
    return list(cv.split(X, y, groups))


def assert_group_disjoint(splits, groups) -> int:
    """Raise AssertionError if any group appears in both train and test of a split. Returns #splits."""
    groups = np.asarray(groups)
    for i, (train, test) in enumerate(splits):
        overlap = set(groups[train]) & set(groups[test])
        assert not overlap, f"Split {i}: groups in train AND test: {sorted(overlap)[:5]}"
    return len(splits)


def compare_models(X, y, groups=None, task: str = "classification", cv=None, models: dict | None = None,
                   n_jobs: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cross-validate several models on identical group-wise folds.

    Returns (summary, folds):
      summary: one row per model with <metric>_mean, <metric>_std and a '<metric>' text column 'mean ± std',
               sorted best first; the Dummy baseline is always included as a reference point.
      folds:   one row per (model, fold) with the raw scores, e.g. for a boxplot.
    Errors are reported as positive numbers (MAE, RMSE: lower is better).
    """
    models = dict(models) if models is not None else get_models(task)
    if "dummy" not in models:
        models = {"dummy": get_models(task)["dummy"], **models}
    cv = cv if cv is not None else make_cv(task, groups)
    splits = get_splits(cv, X, y, groups)
    if groups is not None:
        assert_group_disjoint(splits, groups)
    scoring = scoring_for(task)
    rows = []
    for name, model in models.items():
        res = cross_validate(model, X, y, groups=groups, cv=splits, scoring=scoring, n_jobs=_jobs(n_jobs))
        for fold in range(len(splits)):
            row = {"model": name, "fold": fold}
            for metric in scoring:
                value = res[f"test_{metric}"][fold]
                row[metric] = -value if scoring[metric].startswith("neg_") else value
            row["fit_time"] = res["fit_time"][fold]
            rows.append(row)
    folds = pd.DataFrame(rows)
    summary = folds.groupby("model", sort=False)[list(scoring) + ["fit_time"]].agg(["mean", "std"])
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    for metric in scoring:
        summary[metric] = [f"{m:.3f} ± {s:.3f}" for m, s in zip(summary[f"{metric}_mean"], summary[f"{metric}_std"])]
    first = list(scoring)[0]
    summary = summary.sort_values(f"{first}_mean", ascending=(task != "classification")).reset_index()
    return summary, folds


def tune(model, param_grid: dict, X, y, groups=None, task: str = "classification", cv=None, n_jobs: int | None = None) -> GridSearchCV:
    """Grid search with group-wise CV; groups are passed to fit so the search splits correctly.

    Use the returned best_score_ only as a rough guide: it is optimistically biased because
    the same folds chose the parameters. Use nested_cv for an unbiased estimate.
    """
    cv = cv if cv is not None else make_cv(task, groups)
    search = GridSearchCV(model, param_grid, scoring=primary_metric(task), cv=cv, n_jobs=_jobs(n_jobs), refit=True)
    search.fit(X, y, groups=groups)
    return search


def nested_cv(model, param_grid: dict, X, y, groups=None, task: str = "classification",
              outer_splits: int = 5, inner_splits: int = 3, n_jobs: int | None = None, random_state: int = 42,
              return_predictions: bool = False):
    """Nested CV: the inner grid search sees only the outer training part (and its groups).

    The outer test fold is never used to choose hyperparameters, so the outer scores are an
    honest estimate of 'tune + train' on new subjects. Returns one row per outer fold.
    With return_predictions=True it returns (table, predictions): every sample predicted by the
    model that was tuned and trained without its group. Use these for the confusion matrix and
    the error analysis; predictions of a model tuned on ALL data are optimistic.
    With outer_splits and random_state equal to those of compare_models, the outer folds are
    the same folds as in the model comparison.

    The outer loop is written out by hand on purpose: groups are passed explicitly to the
    inner search.fit(..., groups=...), which works in every scikit-learn version. The
    one-liner cross_validate(GridSearchCV(cv=GroupKFold()), ...) would need metadata routing
    (sklearn.set_config(enable_metadata_routing=True)) in scikit-learn >= 1.4, otherwise
    the inner group splitter receives no groups and every fit fails.
    """
    outer = make_cv(task, groups, n_splits=outer_splits, random_state=random_state)
    splits = get_splits(outer, X, y, groups)
    if groups is not None:
        assert_group_disjoint(splits, groups)
    scorer_name = primary_metric(task)
    rows = []
    predictions = np.empty(len(y), dtype=object)
    for i, (train, test) in enumerate(splits):
        g_train = None if groups is None else np.asarray(groups)[train]
        inner = make_cv(task, g_train, n_splits=inner_splits, random_state=random_state)
        search = GridSearchCV(clone(model), param_grid, scoring=scorer_name, cv=inner, n_jobs=_jobs(n_jobs))
        search.fit(_take(X, train), _take(y, train), groups=g_train)
        score = search.score(_take(X, test), _take(y, test))
        predictions[test] = list(search.predict(_take(X, test)))
        rows.append({"fold": i, "inner_best": search.best_score_, "outer_score": score,
                     "best_params": search.best_params_})
    out = pd.DataFrame(rows)
    if scorer_name.startswith("neg_"):  # report errors as positive numbers
        out[["inner_best", "outer_score"]] = -out[["inner_best", "outer_score"]]
    out.attrs["metric"] = scorer_name.removeprefix("neg_")
    if return_predictions:
        return out, np.array(predictions.tolist())
    return out


def leakage_demo(X, y, groups, task: str = "classification", model=None, n_splits: int = 5,
                 random_state: int = 42) -> pd.DataFrame:
    """Same model, two validation schemes: random KFold (leaky) vs group-wise CV (honest).

    With windows from recordings, random KFold puts neighbouring, nearly identical windows
    in train and test, so its score is inflated. The gap is the size of the leak.
    """
    if model is None:
        model = (RandomForestClassifier if task == "classification" else RandomForestRegressor)(
            n_estimators=200, random_state=random_state, n_jobs=N_JOBS)
    metric = primary_metric(task)
    schemes = {
        "random KFold (leaky)": (KFold(n_splits=n_splits, shuffle=True, random_state=random_state), None),
        "group-wise CV (honest)": (make_cv(task, groups, n_splits=n_splits, random_state=random_state), groups),
    }
    rows = []
    for name, (cv, g) in schemes.items():
        scores = cross_validate(model, X, y, groups=g, cv=cv, scoring=metric)["test_score"]
        scores = -scores if metric.startswith("neg_") else scores
        rows.append({"scheme": name, "metric": metric.removeprefix("neg_"), "mean": scores.mean(),
                     "std": scores.std(), "folds": np.round(scores, 3).tolist()})
    return pd.DataFrame(rows)


def oof_predict(model, X, y, groups=None, task: str = "classification", cv=None) -> np.ndarray:
    """Out-of-fold predictions: every sample is predicted by a model that never saw its group."""
    cv = cv if cv is not None else make_cv(task, groups)
    return cross_val_predict(model, X, y, groups=groups, cv=get_splits(cv, X, y, groups))


def classification_summary(y_true, y_pred, labels=None) -> tuple[str, pd.DataFrame]:
    """Text classification report and confusion matrix (rows = true class, columns = predicted)."""
    labels = labels if labels is not None else sorted(pd.unique(np.asarray(y_true)))
    report = classification_report(y_true, y_pred, labels=labels, zero_division=0)
    cm = pd.DataFrame(confusion_matrix(y_true, y_pred, labels=labels), index=labels, columns=labels)
    cm.index.name, cm.columns.name = "true", "predicted"
    return report, cm


def permutation_importance_cv(model, X: pd.DataFrame, y, groups=None, task: str = "classification", cv=None,
                              n_repeats: int = 5, random_state: int = 42,
                              feature_groups: dict[str, list[str]] | None = None) -> pd.DataFrame:
    """Permutation importance measured on HELD-OUT folds, averaged over the CV splits.

    Shuffling a feature in the test fold and measuring the score drop tells how much the
    model relies on it for unseen subjects. Doing this on training data would reward
    features the model merely memorised.

    feature_groups: optional {group name: [columns]}; all columns of a group are shuffled
    together (e.g. every feature of one sensor channel, see features.group_by_channel).
    Correlated features otherwise hide each other (shuffle one, the model uses its twin),
    and far fewer groups than features also makes this much faster.
    Returns one row per feature (or group): importance_mean, importance_std (across folds).
    """
    X = pd.DataFrame(X)
    feature_groups = feature_groups or {c: [c] for c in X.columns}
    scorer = get_scorer(primary_metric(task))
    rng = np.random.default_rng(random_state)
    drops = []  # one row per fold, one column per group
    for train, test in get_splits(cv if cv is not None else make_cv(task, groups), X, y, groups):
        fitted = clone(model).fit(X.iloc[train], _take(y, train))
        X_test, y_test = X.iloc[test], _take(y, test)
        baseline = scorer(fitted, X_test, y_test)
        fold = []
        for cols in feature_groups.values():
            scores = []
            for _ in range(n_repeats):
                shuffled = X_test.copy()
                order = rng.permutation(len(shuffled))  # same row order for all columns of the group
                shuffled[cols] = X_test[cols].to_numpy()[order]
                scores.append(scorer(fitted, shuffled, y_test))
            fold.append(baseline - np.mean(scores))
        drops.append(fold)
    drops = np.array(drops)
    out = pd.DataFrame({"feature": list(feature_groups), "importance_mean": drops.mean(axis=0),
                        "importance_std": drops.std(axis=0)})
    return out.sort_values("importance_mean", ascending=False).reset_index(drop=True)
