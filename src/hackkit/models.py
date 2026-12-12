"""Model zoo: scikit-learn Pipelines with imputation (and scaling where the model needs it).

Why pipelines: the imputer and scaler are fitted inside each training fold only, so the
test fold never influences preprocessing (no leakage), and every model gets exactly the
same preprocessing (fair comparison).
"""
from __future__ import annotations

import inspect

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (ExtraTreesClassifier, ExtraTreesRegressor, HistGradientBoostingClassifier,
                              HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

try:  # optional: LightGBM is not part of the course requirements
    from lightgbm import LGBMClassifier, LGBMRegressor
    HAS_LIGHTGBM = True
except ImportError:  # pragma: no cover
    HAS_LIGHTGBM = False


class QuantileClipper(BaseEstimator, TransformerMixin):
    """Outlier handling: clip every feature to its [low, high] quantiles learned on the TRAINING fold.

    Because the limits are learned in fit(), putting this inside a Pipeline means the test
    fold never influences them. Extreme values are kept (as the limit), not deleted.
    """

    def __init__(self, low: float = 0.01, high: float = 0.99):
        self.low = low
        self.high = high

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lower_ = np.nanquantile(X, self.low, axis=0)
        self.upper_ = np.nanquantile(X, self.high, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lower_, self.upper_)


def make_pipeline(model, scale: bool) -> Pipeline:
    """imputer (median, robust to outliers) -> optional StandardScaler -> model.

    Distance- and gradient-based models (kNN, SVM, logistic regression) need scaled
    features; tree models do not care, so we skip the scaler for them.
    """
    steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scale", StandardScaler()))
    steps.append(("model", model))
    return Pipeline(steps)


def get_models(task: str = "classification", random_state: int = 42) -> dict[str, Pipeline]:
    """All candidate models for 'classification' or 'regression', always including the Dummy baseline."""
    rs = random_state
    if task == "classification":
        models = {
            "dummy": make_pipeline(DummyClassifier(strategy="most_frequent"), scale=False),
            "logreg": make_pipeline(LogisticRegression(max_iter=2000), scale=True),
            "knn": make_pipeline(KNeighborsClassifier(n_neighbors=5), scale=True),
            "svc_rbf": make_pipeline(SVC(kernel="rbf", C=1.0, gamma="scale", random_state=rs), scale=True),
            "tree": make_pipeline(DecisionTreeClassifier(random_state=rs), scale=False),
            "rf": make_pipeline(RandomForestClassifier(n_estimators=200, random_state=rs), scale=False),
            "extra_trees": make_pipeline(ExtraTreesClassifier(n_estimators=200, random_state=rs), scale=False),
            "hgb": make_pipeline(HistGradientBoostingClassifier(random_state=rs), scale=False),
            "gnb": make_pipeline(GaussianNB(), scale=True),
            "lda": make_pipeline(LinearDiscriminantAnalysis(), scale=True),
        }
        if HAS_LIGHTGBM:
            models["lgbm"] = make_pipeline(LGBMClassifier(n_estimators=200, random_state=rs, verbose=-1, n_jobs=1), scale=False)
    elif task == "regression":
        models = {
            "dummy": make_pipeline(DummyRegressor(strategy="mean"), scale=False),
            "ridge": make_pipeline(Ridge(alpha=1.0), scale=True),
            "knn": make_pipeline(KNeighborsRegressor(n_neighbors=5), scale=True),
            "svr_rbf": make_pipeline(SVR(kernel="rbf", C=1.0, gamma="scale"), scale=True),
            "tree": make_pipeline(DecisionTreeRegressor(random_state=rs), scale=False),
            "rf": make_pipeline(RandomForestRegressor(n_estimators=200, random_state=rs), scale=False),
            "extra_trees": make_pipeline(ExtraTreesRegressor(n_estimators=200, random_state=rs), scale=False),
            "hgb": make_pipeline(HistGradientBoostingRegressor(random_state=rs), scale=False),
        }
        if HAS_LIGHTGBM:
            models["lgbm"] = make_pipeline(LGBMRegressor(n_estimators=200, random_state=rs, verbose=-1, n_jobs=1), scale=False)
    else:
        raise ValueError("task must be 'classification' or 'regression'")
    return models


def logreg_strength_grid() -> dict[str, list]:
    """Regularisation grid for LogisticRegression that works on old and new scikit-learn.

    scikit-learn 1.10 deprecated C in favour of alpha = 1/C (larger alpha = stronger
    regularisation); Colab may still run a version without alpha. Same four settings either way.
    """
    if "alpha" in inspect.signature(LogisticRegression).parameters:
        return {"model__alpha": [100.0, 10.0, 1.0, 0.1]}  # = C in [0.01, 0.1, 1, 10]
    return {"model__C": [0.01, 0.1, 1, 10]}


def get_param_grids(task: str = "classification") -> dict[str, dict[str, list]]:
    """Small grids (a few minutes at most) for GridSearchCV. Keys use the 'model__' pipeline prefix."""
    common = {
        "knn": {"model__n_neighbors": [3, 5, 11, 21], "model__weights": ["uniform", "distance"]},
        "tree": {"model__max_depth": [3, 5, 10, None], "model__min_samples_leaf": [1, 5, 20]},
        "rf": {"model__max_depth": [None, 10], "model__min_samples_leaf": [1, 5]},
        "extra_trees": {"model__max_depth": [None, 10], "model__min_samples_leaf": [1, 5]},
        "hgb": {"model__learning_rate": [0.05, 0.1], "model__max_depth": [None, 5], "model__l2_regularization": [0.0, 1.0]},
        "lgbm": {"model__num_leaves": [15, 31], "model__learning_rate": [0.05, 0.1], "model__min_child_samples": [5, 20]},
    }
    if task == "classification":
        return {
            **common,
            "logreg": logreg_strength_grid(),
            "svc_rbf": {"model__C": [0.1, 1, 10, 100], "model__gamma": ["scale", 0.01, 0.1]},
            # shrinkage regularises the class covariance estimate (helps with many correlated features)
            "lda": {"model__solver": ["lsqr"], "model__shrinkage": [None, "auto", 0.1, 0.5]},
            "gnb": {"model__var_smoothing": [1e-9, 1e-6, 1e-3]},
        }
    return {
        **common,
        "ridge": {"model__alpha": [0.01, 0.1, 1, 10, 100]},
        "svr_rbf": {"model__C": [0.1, 1, 10, 100], "model__epsilon": [0.01, 0.1, 1.0]},
    }
