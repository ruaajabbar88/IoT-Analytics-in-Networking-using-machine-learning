"""Run every experiment of the revised thesis on IoTID20.

Reproduce the reference results (results_reference/) exactly:
    python run_all.py --data "IoT Network Intrusion Dataset.csv" --backend sklearn --out results

Same experiments with real LightGBM + imbalanced-learn (numbers differ slightly):
    python run_all.py --data "IoT Network Intrusion Dataset.csv" --backend lightgbm --out results_lgbm

Quick smoke test (a few minutes, numbers NOT for the thesis):
    python run_all.py --data "IoT Network Intrusion Dataset.csv" --quick --out results_quick

An interrupted run is resumed by re-running the same command: every finished
model / fold / protocol is cached in <out>/_cache.  Use --no-resume to start over.
"""
import argparse
import hashlib
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import sklearn

from src import exp_batch, exp_features, exp_leakage, exp_stream
from src.common import PALETTE, INK_2, Cache, ensure_dir, log, save_json, set_seed, setup_matplotlib
from src.data import load_raw, prepare
from src.models import ALL_MODELS, configure, gbdt_name, smote_name, stratified_cap
from src.report import write_summary

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", module="sklearn")  # ConvergenceWarning noise (MLP / LogReg)


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="IoTID20 CSV (or .zip)")
    p.add_argument("--out", default="results")
    p.add_argument("--backend", default="auto", choices=["auto", "sklearn", "lightgbm"],
                   help="sklearn = reproduce results_reference exactly; lightgbm = real LightGBM")
    p.add_argument("--quick", action="store_true", help="small subsample smoke test")
    p.add_argument("--sample", type=int, default=None,
                   help="stratified subsample of the cleaned data (testing only)")
    p.add_argument("--tasks", nargs="+", default=["binary", "category", "subcategory"])
    p.add_argument("--models", nargs="+", default=ALL_MODELS)
    p.add_argument("--cv-folds", type=int, default=5)
    p.add_argument("--cv-sample", type=int, default=50000,
                   help="rows used for cross-validation (stratified sample); 0 = all")
    p.add_argument("--leakage-sample", type=int, default=150000,
                   help="raw rows used by the leakage ablation (stratified sample); 0 = all")
    p.add_argument("--features-task", default="binary")
    p.add_argument("--stream-tasks", nargs="+", default=["binary", "category"])
    p.add_argument("--stream-max", type=int, default=200000)
    p.add_argument("--no-smote", action="store_true")
    p.add_argument("--smote-ratio", type=float, default=0.5)
    p.add_argument("--knn-cap", type=int, default=50000)
    p.add_argument("--skip", nargs="*", default=[], choices=["batch", "leakage", "features", "stream"])
    p.add_argument("--no-resume", action="store_true", help="ignore and overwrite the cache")
    a = p.parse_args()
    if a.quick:
        a.sample = a.sample or 20000
        a.cv_folds = min(a.cv_folds, 3)
        a.cv_sample = min(a.cv_sample or a.sample, a.sample)
        a.leakage_sample = 20000
        a.stream_max = 20000
    return a


def plot_distribution(report, out):
    plt = setup_matplotlib()
    dist = report["class_distribution"]
    tasks = [t for t in ("category", "subcategory") if t in dist] or list(dist)
    fig, axes = plt.subplots(1, len(tasks), figsize=(5.5 * len(tasks), 3.8))
    axes = np.atleast_1d(axes)
    for ax, t in zip(axes, tasks):
        s = pd.Series(dist[t]).sort_values()
        ax.barh(s.index, s.values, color=PALETTE[0], height=0.7)
        for i, v in enumerate(s.values):
            ax.text(v, i, f" {v:,}", va="center", fontsize=7.5, color=INK_2)
        ax.set_title(f"{t} classes after cleaning")
        ax.set_xlabel("Number of flows")
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, s.max() * 1.22)
    fig.savefig(os.path.join(out, "class_distribution.png"))
    plt.close(fig)


def accuracy_ceiling(X, labels):
    """Highest accuracy any classifier can reach: identical feature vectors with
    different labels can only be classified correctly for their majority label."""
    h = pd.util.hash_pandas_object(X, index=False).values
    out = {}
    for t in labels.columns:
        best = pd.DataFrame({"h": h, "y": labels[t].values}).groupby(["h", "y"]).size() \
                 .groupby(level=0).max().sum()
        out[t] = round(float(best / len(labels)), 4)
    return out



def file_md5(path, block=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


def code_fingerprint():
    """MD5 over every Python file that can affect the results: the two run
    scripts (run_all.py, run_extra.py) and the package src/."""
    h = hashlib.md5()
    root = os.path.dirname(os.path.abspath(__file__))
    files = [os.path.join(root, f) for f in ("run_all.py", "run_extra.py")]
    src = os.path.join(root, "src")
    files += [os.path.join(src, f) for f in sorted(os.listdir(src)) if f.endswith(".py")]
    for path in files:
        if os.path.exists(path):
            with open(path, "rb") as f:
                h.update(os.path.relpath(path, root).encode()); h.update(f.read())
    return h.hexdigest()[:10]


def main():
    a = parse()
    set_seed()
    backend = configure(a.backend)
    out = ensure_dir(a.out)
    settings = {
        "backend": backend, "tasks": a.tasks, "models": a.models, "smote": not a.no_smote,
        "smote_ratio": a.smote_ratio, "knn_cap": a.knn_cap, "cv_folds": a.cv_folds,
        "cv_sample": a.cv_sample or None, "sample": a.sample,
        "leakage_sample": a.leakage_sample or None, "features_task": a.features_task,
        "stream_tasks": [t for t in a.stream_tasks if t in a.tasks], "stream_modes": ["time", "scenario"],
        "stream_max": a.stream_max, "stream_model": "LightGBM", "init_window": 20000, "chunk": 1000,
        "retrain_every": 20000, "slide_window": 50000, "min_drift_window": 5000,
        "memory_per_class": 2000,
    }
    # results of different settings never share a cache folder
    # the cache key covers the settings, the data file and the code, so a changed
    # dataset or changed code never reuses results computed for another version
    data_md5 = file_md5(a.data)
    fp = hashlib.md5(json.dumps({**{k: v for k, v in settings.items() if k not in ("models", "tasks")},
                                 "data_md5": data_md5, "code": code_fingerprint()},
                                sort_keys=True).encode()).hexdigest()[:10]
    cfg = dict(settings, cache=Cache(os.path.join(out, "_cache", fp), enabled=not a.no_resume))
    env = {"data_md5": data_md5, "code_fingerprint": code_fingerprint(), "gradient_boosting_used": gbdt_name(), "smote_implementation": smote_name(),
           "cpu_count": os.cpu_count(), "config": settings}
    log(f"Backend: {backend} | gradient boosting: {gbdt_name()} | SMOTE: {smote_name()}")

    df_raw = load_raw(a.data)
    X, labels, ts, report = prepare(df_raw)
    report["accuracy_ceiling_after_dedup"] = accuracy_ceiling(X, labels)
    report["raw_exact_duplicates_including_identifiers"] = int(df_raw.duplicated().sum())
    if a.sample and len(X) > a.sample:
        idx, _ = stratified_cap(np.arange(len(X)).reshape(-1, 1), labels[a.tasks[0]].values, a.sample)
        idx = np.sort(idx.ravel())
        X, labels = X.iloc[idx].reset_index(drop=True), labels.iloc[idx].reset_index(drop=True)
        ts = ts.iloc[idx].reset_index(drop=True) if ts is not None else None
        report["subsampled_to"] = int(len(X))
    save_json(report, os.path.join(out, "data_report.json"))
    plot_distribution(report, out)

    if "batch" not in a.skip:
        exp_batch.run(X, labels, a.models, out, cfg)
    if "leakage" not in a.skip:
        exp_leakage.run(df_raw, out, cfg, max_rows=a.leakage_sample or None,
                        tasks=[t for t in ("binary", "category") if t in a.tasks])
    if "features" not in a.skip and a.features_task in a.tasks:
        exp_features.run(X, labels, out, cfg, task=a.features_task)
    if "stream" not in a.skip:
        exp_stream.run(X, labels, ts, out, cfg)

    save_json(env, os.path.join(out, "environment.json"))
    write_summary(out)
    log(f"All done. Results in: {os.path.abspath(out)}  (summary: RESULTS_SUMMARY.md)")


if __name__ == "__main__":
    main()
