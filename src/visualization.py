"""Reproducible figures and permutation-based feature importance."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.inspection import permutation_importance

from . import config

DARK_SURFACE = "#111614"
DARK_INNER = "#171D1A"
TEXT_PRIMARY = "#F8FAFC"
TEXT_MUTED = "#9CA3AF"
GRID_COLOR = "#222B27"
ACCENT_SKY = "#22D3EE"
ACCENT_GREEN = "#34D399"
ACCENT_AMBER = "#F59E0B"
ACCENT_SLATE = "#6B7280"

sns.set_theme(
    style="darkgrid",
    rc={
        "figure.facecolor": DARK_SURFACE,
        "axes.facecolor": DARK_INNER,
        "axes.edgecolor": GRID_COLOR,
        "axes.labelcolor": TEXT_PRIMARY,
        "axes.titlecolor": TEXT_PRIMARY,
        "grid.color": GRID_COLOR,
        "grid.linestyle": "--",
        "grid.alpha": 0.7,
        "text.color": TEXT_PRIMARY,
        "xtick.color": TEXT_MUTED,
        "ytick.color": TEXT_MUTED,
        "legend.facecolor": DARK_SURFACE,
        "legend.edgecolor": GRID_COLOR,
    },
)


def _style_ax(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRID_COLOR)
    ax.spines["bottom"].set_color(GRID_COLOR)


def _save(fig, path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_target_distribution(y: pd.Series, path) -> None:
    fig, ax = plt.subplots(figsize=(7, 3.3))
    counts = y.map({0: "no", 1: "yes"}).value_counts().reindex(["no", "yes"], fill_value=0)
    bars = ax.bar(counts.index, counts.values, color=[ACCENT_SKY, ACCENT_GREEN], width=0.52)
    for bar, val in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + max(counts.values) * 0.025,
            f"{val:,}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color=TEXT_PRIMARY,
        )
    ax.set_ylim(0, max(counts.values) * 1.15)
    _style_ax(ax)
    ax.set(title="Term deposit subscription", xlabel="Subscribed", ylabel="Clients")
    _save(fig, path)


def plot_numeric_distributions(X: pd.DataFrame, path) -> None:
    columns = ["age", "balance", "campaign", "previous"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, column in zip(axes.ravel(), columns):
        if column in X.columns:
            sns.histplot(X[column], bins=40, ax=ax, color=ACCENT_SKY, edgecolor=DARK_INNER)
            ax.set_title(column)
            _style_ax(ax)
    _save(fig, path)


def plot_model_comparison(comparison: pd.DataFrame, path) -> None:
    metrics = ["precision", "recall", "f1", "roc_auc"]
    frame = comparison[metrics]
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    x = np.arange(len(frame.index))
    width = 0.19
    palette = [ACCENT_SLATE, ACCENT_AMBER, ACCENT_SKY, ACCENT_GREEN]
    for idx, (metric, color) in enumerate(zip(metrics, palette)):
        offset = (idx - 1.5) * width
        bars = ax.bar(x + offset, frame[metric], width, label=metric.upper(), color=color)
        for bar in bars:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                height + 0.015,
                f"{height:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
                color=TEXT_PRIMARY,
            )
    ax.set_xticks(x)
    ax.set_xticklabels(frame.index)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Model comparison (test set)")
    ax.legend(frameon=True, ncol=4, loc="upper right")
    _style_ax(ax)
    _save(fig, path)


def plot_confusion_matrix(matrix: list[list[int]], path) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    dark_cmap = LinearSegmentedColormap.from_list(
        "dark_emerald", ["#0D261C", "#065F46", "#10B981"]
    )
    sns.heatmap(
        np.array(matrix),
        annot=True,
        fmt="d",
        cmap=dark_cmap,
        cbar=False,
        linewidths=1,
        linecolor=DARK_SURFACE,
        annot_kws={"color": "#F8FAFC", "fontweight": "bold"},
        xticklabels=["predicted no", "predicted yes"],
        yticklabels=["actual no", "actual yes"],
        ax=ax,
    )
    ax.set_title("Confusion matrix")
    _save(fig, path)


def plot_roc_curve(roc: dict, path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(roc["fpr"], roc["tpr"], color=ACCENT_GREEN, linewidth=2.2, label="model")
    ax.plot([0, 1], [0, 1], linestyle="--", color=TEXT_MUTED, label="chance")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve")
    ax.legend(loc="lower right")
    _style_ax(ax)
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
    ax.barh(
        frame["feature"],
        frame["mean"],
        xerr=frame["std"],
        color=ACCENT_AMBER,
        error_kw={"ecolor": TEXT_MUTED, "capsize": 3},
    )
    ax.set(title="Permutation importance (drop in ROC-AUC)", xlabel="Mean decrease in ROC-AUC")
    _style_ax(ax)
    _save(fig, path)
