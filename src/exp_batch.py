"""Experiment 1 - offline (batch) learning with a leakage-free protocol.

For every task (binary / category / subcategory) and every model:
  * stratified 70/30 hold-out split (split FIRST, then scale & SMOTE the
    training part only);
  * test metrics, per-class report, confusion matrix, ROC;
  * training time, inference time per 1,000 flows, model size (edge relevance);
  * stratified k-fold cross-validation (mean +/- std);
  * McNemar test between the two best models.
"""
import os
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder

from .common import SEED, ensure_dir, log, model_size_kb, save_json
from .metrics import (compute_metrics, mcnemar, per_class_report, plot_confusion,
                      plot_metric_bars, plot_roc, roc_inputs)
from .models import display_name, fit_leakage_free, stratified_cap


def encode(labels, task):
    le = LabelEncoder().fit(labels[task])
    y = le.transform(labels[task])
    names = list(le.classes_)
    normal = names.index("Normal") if "Normal" in names else None
    return y, names, normal


def run_holdout(X, y, names, normal, models, out, task, cfg):
    Xtr, Xte, ytr, yte = train_test_split(X.values, y, test_size=0.3, stratify=y,
                                          random_state=SEED)
    rows, preds, curves = [], {}, []
    cache = cfg["cache"]
    for name in models:
        hit = cache.get(f"holdout_{task}_{name}")
        if hit is None:
            log(f"[{task}] hold-out: training {name} ...")
            t0 = time.perf_counter()
            pipe = fit_leakage_free(name, Xtr, ytr, use_smote=cfg["smote"],
                                    smote_ratio=cfg["smote_ratio"], knn_cap=cfg["knn_cap"])
            t_train = time.perf_counter() - t0
            t0 = time.perf_counter()
            yp = pipe.predict(Xte)
            t_inf = time.perf_counter() - t0
            proba = pipe.predict_proba(Xte) if hasattr(pipe, "predict_proba") else None
            m = compute_metrics(yte, yp, proba, list(range(len(names))), normal)
            m.update({"Model": display_name(name), "Train_time_s": t_train,
                      "Inference_ms_per_1k": 1000 * t_inf / len(yte) * 1000,
                      "Model_size_KB": model_size_kb(pipe)})
            hit = cache.put(f"holdout_{task}_{name}", {"m": m, "yp": yp, "proba": proba})
        else:
            log(f"[{task}] hold-out: {name} loaded from cache")
        m, yp, proba = hit["m"], hit["yp"], hit["proba"]
        rows.append(m)
        preds[name] = yp
        plot_confusion(yte, yp, names, f"{display_name(name)} - {task} task",
                       os.path.join(out, f"cm_{task}_{name}.png"))
        if proba is not None:
            yb, sc = roc_inputs(yte, proba, len(names))
            curves.append((display_name(name), yb, sc))
        per_class_report(yte, yp, names).to_csv(os.path.join(out, f"perclass_{task}_{name}.csv"))
    df = pd.DataFrame(rows).set_index("Model")
    df = df.sort_values("F1_macro", ascending=False)
    df.to_csv(os.path.join(out, f"holdout_{task}.csv"), float_format="%.6f")
    plot_metric_bars(df, ["Accuracy", "Precision_macro", "Recall_macro", "F1_macro"],
                     f"Hold-out test results - {task} task", os.path.join(out, f"bars_{task}.png"))
    if curves:
        plot_roc(curves, f"ROC curves - {task} task" + (" (micro-average)" if len(names) > 2 else ""),
                 os.path.join(out, f"roc_{task}.png"))
    # statistical comparison of the two best models
    inv = {display_name(k): k for k in models}
    best, second = df.index[0], df.index[1] if len(df) > 1 else None
    stat = mcnemar(yte, preds[inv[best]], preds[inv[second]]) if second else None
    if stat:
        stat.update({"model_A": best, "model_B": second})
    return df, stat, {"n_train": int(len(ytr)), "n_test": int(len(yte))}


def run_cv(X, y, models, task, cfg):
    k = cfg["cv_folds"]
    Xv, yv = X.values, y
    if cfg.get("cv_sample"):
        Xv, yv = stratified_cap(Xv, yv, cfg["cv_sample"])
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=SEED)
    rows = []
    cache = cfg["cache"]
    for name in models:
        for fold, (tr, te) in enumerate(skf.split(Xv, yv)):
            key = f"cv_{task}_{name}_fold{fold+1}of{k}"
            row = cache.get(key)
            if row is None:
                log(f"[{task}] CV fold {fold+1}/{k}: {name}")
                pipe = fit_leakage_free(name, Xv[tr], yv[tr], use_smote=cfg["smote"],
                                        smote_ratio=cfg["smote_ratio"], knn_cap=cfg["knn_cap"])
                yp = pipe.predict(Xv[te])
                m = compute_metrics(yv[te], yp)
                row = cache.put(key, {"Model": display_name(name), "Fold": fold + 1,
                                      "Accuracy": m["Accuracy"], "F1_macro": m["F1_macro"],
                                      "MCC": m["MCC"]})
            rows.append(row)
    folds = pd.DataFrame(rows)
    summ = folds.groupby("Model")[["Accuracy", "F1_macro", "MCC"]].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    return folds, summ.sort_values("F1_macro_mean", ascending=False)


def run(X, labels, models, out_root, cfg):
    out = ensure_dir(os.path.join(out_root, "batch"))
    summary = {}
    for task in cfg["tasks"]:
        if task not in labels.columns:
            continue
        y, names, normal = encode(labels, task)
        df, stat, sizes = run_holdout(X, y, names, normal, models, out, task, cfg)
        summary[task] = {"classes": names, "sizes": sizes, "mcnemar_best_vs_second": stat}
        if cfg["cv_folds"] and cfg["cv_folds"] > 1:
            folds, summ = run_cv(X, y, models, task, cfg)
            folds.to_csv(os.path.join(out, f"cv_folds_{task}.csv"), index=False, float_format="%.6f")
            summ.to_csv(os.path.join(out, f"cv_summary_{task}.csv"), float_format="%.6f")
    save_json(summary, os.path.join(out, "batch_summary.json"))
    return summary
