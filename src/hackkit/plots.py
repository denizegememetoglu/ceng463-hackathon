"""Standard figures. Every function returns the matplotlib Figure so it can be saved."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import learning_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import evaluate as _evaluate
from .evaluate import make_cv, primary_metric


def plot_raw_by_label(df: pd.DataFrame, cols: list[str], label_col: str = "label", seconds: float = 5.0,
                      group_col: str = "recording_id"):
    """First `seconds` of one recording per label: shows what each class looks like."""
    labels = sorted(df[label_col].unique())
    fig, axes = plt.subplots(len(labels), 1, figsize=(10, 1.8 * len(labels)), sharex=True, squeeze=False)
    for ax, label in zip(axes[:, 0], labels):
        first_rec = df.loc[df[label_col] == label, group_col].iloc[0]
        rec = df[df[group_col] == first_rec]
        rec = rec[rec["t"] <= rec["t"].min() + seconds]
        for c in cols:
            ax.plot(rec["t"] - rec["t"].min(), rec[c], lw=0.8, label=c)
        ax.set_ylabel(label)
    axes[0, 0].legend(loc="upper right", ncol=len(cols), fontsize=8)
    axes[-1, 0].set_xlabel("time (s)")
    fig.tight_layout()
    return fig


def plot_windows(windows: list[pd.DataFrame], meta: pd.DataFrame, col: str, per_label: int = 3,
                 label_col: str = "label"):
    """A few example windows of one channel per label (sanity check of the windowing)."""
    labels = sorted(meta[label_col].unique())
    fig, axes = plt.subplots(1, len(labels), figsize=(3 * len(labels), 2.5), sharey=True, squeeze=False)
    for ax, label in zip(axes[0], labels):
        for i in meta.index[meta[label_col] == label][:per_label]:
            w = windows[i]
            ax.plot(w["t"] - w["t"].iloc[0], w[col], lw=0.8)
        ax.set_title(label)
        ax.set_xlabel("s")
    axes[0, 0].set_ylabel(col)
    fig.tight_layout()
    return fig


def plot_embedding(X, y, method: str = "pca", random_state: int = 42):
    """2-D view of the feature space (PCA, or t-SNE with method='tsne'), coloured by label.

    Exploration only: well separated clusters suggest an easy problem, but the plot uses
    all data, so it is not an evaluation.
    """
    Xs = make_pipeline(SimpleImputer(strategy="median"), StandardScaler()).fit_transform(X)
    if method == "pca":
        pca = PCA(n_components=2, random_state=random_state)
        Z = pca.fit_transform(Xs)
        title = f"PCA (explained variance {pca.explained_variance_ratio_.sum():.0%})"
    else:
        Z = TSNE(n_components=2, random_state=random_state, perplexity=min(30, len(Xs) - 1)).fit_transform(Xs)
        title = "t-SNE"
    fig, ax = plt.subplots(figsize=(6, 5))
    y = np.asarray(y)
    for label in sorted(pd.unique(y)):
        m = y == label
        ax.scatter(Z[m, 0], Z[m, 1], s=8, alpha=0.7, label=str(label))
    ax.set_title(title)
    ax.legend(markerscale=2, fontsize=8)
    fig.tight_layout()
    return fig


def plot_confusion(y_true, y_pred, labels=None, normalize: bool = True):
    """Confusion matrix; normalised per true class (rows sum to 1) so class sizes do not hide errors."""
    labels = labels if labels is not None else sorted(pd.unique(np.asarray(y_true)))
    cm = confusion_matrix(y_true, y_pred, labels=labels, normalize="true" if normalize else None)
    fig, ax = plt.subplots(figsize=(max(3.5, 1 + 0.8 * len(labels)), max(3.0, 0.8 + 0.7 * len(labels))))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{cm[i, j]:.2f}" if normalize else int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    return fig


def plot_cv_scores(folds: pd.DataFrame, metric: str = "f1_macro"):
    """Boxplot of per-fold scores per model (output 'folds' of compare_models): shows the spread, not only the mean."""
    order = folds.groupby("model")[metric].mean().sort_values().index.tolist()
    fig, ax = plt.subplots(figsize=(7, 0.4 * len(order) + 1.5))
    ax.boxplot([folds.loc[folds["model"] == m, metric] for m in order], vert=False)
    ax.set_yticks(range(1, len(order) + 1), order)
    ax.set_xlabel(f"{metric} per fold")
    fig.tight_layout()
    return fig


def plot_learning_curve(model, X, y, groups=None, task: str = "classification", cv=None, random_state: int = 42):
    """Train vs validation score for growing training sets.

    Large gap = overfitting (more data or regularisation helps); both low = underfitting.
    shuffle=True matters: learning_curve otherwise takes the FIRST rows of each training fold,
    and data sorted by subject and label would give small subsets with only some classes.
    The validation folds stay group-disjoint either way.
    """
    cv = cv if cv is not None else make_cv(task, groups)
    sizes, train, val = learning_curve(model, X, y, groups=groups, cv=cv, scoring=primary_metric(task),
                                       train_sizes=np.linspace(0.2, 1.0, 5), n_jobs=_evaluate.N_JOBS,
                                       shuffle=True, random_state=random_state)
    sign = -1 if primary_metric(task).startswith("neg_") else 1
    fig, ax = plt.subplots(figsize=(6, 4))
    for scores, name in ((train, "train"), (val, "validation")):
        m, s = sign * scores.mean(axis=1), scores.std(axis=1)
        ax.plot(sizes, m, "o-", label=name)
        ax.fill_between(sizes, m - s, m + s, alpha=0.2)
    ax.set_xlabel("training samples")
    ax.set_ylabel(primary_metric(task).removeprefix("neg_"))
    ax.legend()
    fig.tight_layout()
    return fig


def plot_importance(importance: pd.DataFrame, top: int = 15):
    """Bar chart of permutation_importance_cv output (held-out importance, with std across folds)."""
    imp = importance.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 0.3 * len(imp) + 1.2))
    ax.barh(imp["feature"], imp["importance_mean"], xerr=imp["importance_std"], color="tab:blue")
    ax.set_xlabel("score drop when the feature is shuffled (held-out folds)")
    fig.tight_layout()
    return fig


def plot_feature_distributions(df: pd.DataFrame, features: list[str], label_col: str = "label"):
    """Boxplots of a few features per class: does the feature separate the classes?"""
    labels = sorted(df[label_col].unique())
    fig, axes = plt.subplots(1, len(features), figsize=(3.2 * len(features), 3), squeeze=False)
    for ax, feat in zip(axes[0], features):
        ax.boxplot([df.loc[df[label_col] == lab, feat].dropna() for lab in labels])
        ax.set_xticks(range(1, len(labels) + 1), labels, rotation=45, ha="right")
        ax.set_title(feat, fontsize=9)
    fig.tight_layout()
    return fig
