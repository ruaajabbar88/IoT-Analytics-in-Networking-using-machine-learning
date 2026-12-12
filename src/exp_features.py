"""Experiment 3 - feature selection for resource-constrained (edge) IoT gateways.

Features are ranked on the TRAINING split only (Random-Forest impurity
importance), then light models are retrained on the top-k features.  The
result shows how much accuracy is kept while cutting the number of features
that a gateway must extract per flow, the model size and the inference time.
"""
import os
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .common import SEED, PALETTE, INK_2, ensure_dir, log, model_size_kb, setup_matplotlib
from .exp_batch import encode
from .metrics import compute_metrics
from .models import display_name, fit_leakage_free, make_model


def run(X, labels, out_root, cfg, task="category", models=("LightGBM", "DecisionTree"),
        ks=(3, 5, 10, 15, 20, 30)):
    out = ensure_dir(os.path.join(out_root, "features"))
    if task not in labels.columns:
        task = labels.columns[0]
    y, names, normal = encode(labels, task)
    Xtr, Xte, ytr, yte = train_test_split(X.values, y, test_size=0.3, stratify=y, random_state=SEED)
    cache = cfg["cache"]
    rank = cache.get(f"features_rank_{task}")
    if rank is None:
        log(f"[features] ranking features on training split ({task})")
        rf = make_model("RandomForest").fit(Xtr, ytr)
        rank = cache.put(f"features_rank_{task}", pd.Series(rf.feature_importances_, index=X.columns)
                         .sort_values(ascending=False))
    rank.to_csv(os.path.join(out, f"feature_ranking_{task}.csv"), header=["importance"])

    ks = sorted({k for k in ks if k < X.shape[1]} | {X.shape[1]})
    rows = []
    for mname in models:
        for k in ks:
            hit = cache.get(f"features_{task}_{mname}_k{k}")
            if hit is not None:
                rows.append(hit)
                continue
            cols = [X.columns.get_loc(c) for c in rank.index[:k]]
            t0 = time.perf_counter()
            pipe = fit_leakage_free(mname, Xtr[:, cols], ytr, use_smote=cfg["smote"],
                                    smote_ratio=cfg["smote_ratio"], knn_cap=cfg["knn_cap"])
            ttr = time.perf_counter() - t0
            t0 = time.perf_counter()
            yp = pipe.predict(Xte[:, cols])
            tin = time.perf_counter() - t0
            m = compute_metrics(yte, yp, normal_label=normal)
            rows.append(cache.put(f"features_{task}_{mname}_k{k}", {
                "Model": display_name(mname), "k_features": k, "Accuracy": m["Accuracy"],
                "F1_macro": m["F1_macro"], "MCC": m["MCC"], "Train_time_s": ttr,
                "Inference_ms_per_1k": tin / len(yte) * 1e6, "Model_size_KB": model_size_kb(pipe)}))
            log(f"[features] {mname} k={k}: F1_macro={m['F1_macro']:.4f}")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, f"feature_selection_{task}.csv"), index=False, float_format="%.6f")
    _plot(df, rank, task, out)
    return df, rank


def _plot(df, rank, task, out):
    plt = setup_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for i, (m, d) in enumerate(df.groupby("Model", sort=False)):
        axes[0].plot(d["k_features"], d["F1_macro"] * 100, marker="o", ms=6, color=PALETTE[i], label=m)
        axes[1].plot(d["k_features"], d["Inference_ms_per_1k"], marker="o", ms=6, color=PALETTE[i], label=m)
    axes[0].set_xlabel("Number of selected features (k)")
    axes[0].set_ylabel("Macro F1-score (%)")
    axes[0].set_title("Detection quality vs. feature count")
    axes[1].set_xlabel("Number of selected features (k)")
    axes[1].set_ylabel("Inference time (ms per 1,000 flows)")
    axes[1].set_title("Inference cost vs. feature count")
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Feature selection for edge deployment ({task} task)", y=1.02)
    fig.savefig(os.path.join(out, f"feature_selection_{task}.png"))
    plt.close(fig)

    top = rank.head(20)[::-1]
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.barh(top.index, top.values * 100, color=PALETTE[0], height=0.7)
    ax.set_xlabel("Random-Forest importance (%)")
    ax.set_title(f"Top-20 flow features ({task} task, identifiers removed)")
    ax.grid(axis="y", visible=False)
    fig.savefig(os.path.join(out, f"top20_features_{task}.png"))
    plt.close(fig)
