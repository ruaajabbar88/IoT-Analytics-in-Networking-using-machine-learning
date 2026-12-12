"""Evaluation metrics, statistical test and figures."""
import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score, matthews_corrcoef, precision_score,
                             recall_score, roc_auc_score, roc_curve, auc)
from sklearn.preprocessing import label_binarize

from .common import PALETTE, INK, INK_2, setup_matplotlib


def compute_metrics(y_true, y_pred, proba=None, classes=None, normal_label=None):
    m = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Balanced_Accuracy": balanced_accuracy_score(y_true, y_pred),
        "Precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "Recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "F1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "F1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "MCC": matthews_corrcoef(y_true, y_pred),
    }
    if proba is not None and classes is not None:
        try:
            if len(classes) == 2:
                m["ROC_AUC"] = roc_auc_score(y_true, proba[:, 1])
            else:
                m["ROC_AUC"] = roc_auc_score(y_true, proba, multi_class="ovr",
                                             average="macro", labels=classes)
        except ValueError:
            m["ROC_AUC"] = np.nan
    if normal_label is not None:
        # IDS-specific: false-alarm rate (normal flagged as attack) and
        # detection rate (attacks flagged as any attack)
        is_norm = np.asarray(y_true) == normal_label
        pred_norm = np.asarray(y_pred) == normal_label
        m["False_Alarm_Rate"] = float((~pred_norm & is_norm).sum() / max(is_norm.sum(), 1))
        m["Detection_Rate"] = float((~pred_norm & ~is_norm).sum() / max((~is_norm).sum(), 1))
    return m


def mcnemar(y_true, pred_a, pred_b):
    """McNemar test (with continuity correction) between two classifiers."""
    a_ok = np.asarray(pred_a) == np.asarray(y_true)
    b_ok = np.asarray(pred_b) == np.asarray(y_true)
    n01 = int((a_ok & ~b_ok).sum())
    n10 = int((~a_ok & b_ok).sum())
    if n01 + n10 == 0:
        return {"n01": n01, "n10": n10, "chi2": 0.0, "p_value": 1.0}
    stat = (abs(n01 - n10) - 1) ** 2 / (n01 + n10)
    return {"n01": n01, "n10": n10, "chi2": float(stat), "p_value": float(chi2.sf(stat, 1))}


def per_class_report(y_true, y_pred, class_names):
    rep = classification_report(y_true, y_pred, labels=range(len(class_names)),
                                target_names=class_names, output_dict=True, zero_division=0)
    return pd.DataFrame(rep).T


# ------------------------------------------------------------------ figures
def plot_confusion(y_true, y_pred, class_names, title, path):
    plt = setup_matplotlib()
    cm = confusion_matrix(y_true, y_pred, labels=range(len(class_names)))
    cmn = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    n = len(class_names)
    fig, ax = plt.subplots(figsize=(1.1 * n + 2.6, 1.0 * n + 2.0))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.grid(False)
    ax.set_xticks(range(n), class_names, rotation=40, ha="right")
    ax.set_yticks(range(n), class_names)
    for i in range(n):
        for j in range(n):
            v = cmn[i, j]
            ax.text(j, i, f"{v*100:.1f}%\n({cm[i, j]:,})", ha="center", va="center",
                    fontsize=7.5, color="white" if v > 0.55 else INK)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row-normalised rate")
    fig.savefig(path)
    plt.close(fig)


def plot_metric_bars(df, metrics, title, path):
    """Grouped horizontal bars: one group per model, one bar per metric."""
    plt = setup_matplotlib()
    models = list(df.index)
    k = len(metrics)
    h = 0.8 / k
    fig, ax = plt.subplots(figsize=(8, 0.55 * len(models) * k / 2 + 1.8))
    y = np.arange(len(models))
    for i, m in enumerate(metrics):
        vals = df[m].values * 100
        ax.barh(y + (i - (k - 1) / 2) * h, vals, height=h * 0.9, color=PALETTE[i], label=m.replace("_", " "))
        for yy, v in zip(y + (i - (k - 1) / 2) * h, vals):
            ax.text(v + 0.3, yy, f"{v:.2f}", va="center", fontsize=7, color=INK_2)
    ax.set_yticks(y, models)
    ax.invert_yaxis()
    lo = max(0, np.nanmin(df[metrics].values) * 100 - 5)
    ax.set_xlim(lo, 103)
    ax.set_xlabel("Score (%)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=k, fontsize=8)
    ax.set_title(title, pad=30)
    fig.savefig(path)
    plt.close(fig)


def plot_roc(curves, title, path):
    """curves: list of (label, y_true_bin (n,c) or (n,), score (n,c) or (n,))."""
    plt = setup_matplotlib()
    fig, ax = plt.subplots(figsize=(5.6, 5))
    for i, (label, yb, sc) in enumerate(curves):
        fpr, tpr, _ = roc_curve(np.ravel(yb), np.ravel(sc))
        ax.plot(fpr, tpr, color=PALETTE[i % len(PALETTE)], label=f"{label} (AUC={auc(fpr, tpr):.4f})")
    ax.plot([0, 1], [0, 1], ls="--", color=INK_2, lw=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=8)
    fig.savefig(path)
    plt.close(fig)


def roc_inputs(y_true, proba, n_classes):
    if n_classes == 2:
        return np.asarray(y_true), proba[:, 1]
    return label_binarize(y_true, classes=range(n_classes)), proba  # micro-average
