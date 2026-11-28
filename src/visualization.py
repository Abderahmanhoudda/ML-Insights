"""Reproducible figures and permutation-based feature importance."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.inspection import permutation_importance

from . import config

sns.set_theme(style="whitegrid", palette="muted")


def _save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_target_distribution(y: pd.Series, path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.countplot(x=y.map({0: "no", 1: "yes"}), ax=ax, color="#1E40AF")
    ax.set(title="Term deposit subscription", xlabel="Subscribed", ylabel="Clients")
    _save(fig, path)


def plot_numeric_distributions(X: pd.DataFrame, path) -> None:
    columns = ["age", "balance", "campaign", "previous"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, column in zip(axes.ravel(), columns):
        if column in X.columns:
            sns.histplot(X[column], bins=40, ax=ax, color="#1E40AF")
            ax.set_title(column)
    _save(fig, path)


def plot_confusion_matrix(matrix: list[list[int]], path) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        np.array(matrix),
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["predicted no", "predicted yes"],
        yticklabels=["actual no", "actual yes"],
        ax=ax,
    )
    ax.set_title("Confusion matrix")
    _save(fig, path)


def plot_roc_curve(roc: dict, path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(roc["fpr"], roc["tpr"], color="#1E40AF", linewidth=2, label="model")
    ax.plot([0, 1], [0, 1], linestyle="--", color="#94A3B8", label="chance")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve")
    ax.legend(loc="lower right")
    _save(fig, path)


def compute_feature_importance(model, X_test, y_test, top_n: int = 12) -> list[dict]:
    """Permutation importance on a sample; describes association, not causation."""
    sample_size = min(1500, len(X_test))
    result = permutation_importance(
        model,
        X_test.iloc[:sample_size],
        y_test.iloc[:sample_size],
        scoring="roc_auc",
        n_repeats=3,
        random_state=config.RANDOM_STATE,
        n_jobs=-1,
    )
    order = np.argsort(result.importances_mean)[::-1][:top_n]
    return [
        {
            "feature": X_test.columns[index],
            "mean": float(result.importances_mean[index]),
            "std": float(result.importances_std[index]),
        }
        for index in order
    ]


def plot_feature_importance(importances: list[dict], path) -> None:
    frame = pd.DataFrame(importances).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(frame["feature"], frame["mean"], xerr=frame["std"], color="#D97706")
    ax.set(title="Permutation importance (drop in ROC-AUC)", xlabel="Mean decrease in ROC-AUC")
    _save(fig, path)
