"""Additional experiments requested in the review of the thesis.

    python run_extra.py --data "IoT Network Intrusion Dataset.csv" --backend lightgbm --out results_extra

E1  Class-imbalance handling: no resampling, SMOTE (training set only),
    random oversampling and class weighting, on the binary and category
    tasks with LightGBM (same 70/30 stratified split as Experiment 1).
E2  Grouped split: all flows that share the same feature vector are kept in
    the same part (training or test), so the model never sees in training a
    feature vector that appears in the test set.  Compared with the random
    stratified split, on all three tasks with LightGBM + SMOTE.
E3  DDM sensitivity: the drift-triggered strategy of Experiment 4 (category
    task, scenario order) with four pairs of warning/drift thresholds, and
    the delay between the first appearance of each new attack family and the
    first retraining after it.

Every experiment writes its CSV as soon as it finishes.  A finished
experiment is skipped when the command is run again, but only if the data
file and the code are unchanged (recorded in run_info.json); --force reruns
everything.
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.metrics import recall_score
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler

from src import exp_stream, models
from src.common import SEED, ensure_dir, log, set_seed
from src.data import load_raw, prepare
from src.exp_batch import encode
from src.metrics import compute_metrics
from run_all import code_fingerprint, file_md5


# ------------------------------------------------------------------ helpers
def targets_for(y, ratio=0.5):
    classes, counts = np.unique(y, return_counts=True)
    n = int(ratio * counts.max())
    return {c: n for c, k in zip(classes, counts) if 1 < k < n}


def random_oversample(X, y, ratio=0.5, seed=SEED):
    rng = np.random.default_rng(seed)
    Xs, ys = [X], [y]
    for c, n in targets_for(y, ratio).items():
        idx = np.flatnonzero(y == c)
        extra = rng.choice(idx, n - len(idx), replace=True)
        Xs.append(X[extra]); ys.append(y[extra])
    return np.vstack(Xs), np.concatenate(ys)


def fit_variant(variant, Xtr, ytr):
    """Scaling is always fitted on the training data only."""
    if variant == "SMOTE":
        return models.fit_leakage_free("LightGBM", Xtr, ytr, use_smote=True, smote_ratio=0.5)
    if variant == "No resampling":
        return models.fit_leakage_free("LightGBM", Xtr, ytr, use_smote=False)
    scaler = MinMaxScaler().fit(Xtr)
    Xs = scaler.transform(Xtr).astype(np.float32)
    y = np.asarray(ytr)
    m = models.make_model("LightGBM")
    if variant == "Random oversampling":
        Xs, y = random_oversample(Xs, y)
    elif variant == "Class weighting":
        m.set_params(class_weight="balanced")
    else:
        raise ValueError(variant)
    m.fit(Xs, y)
    return Pipeline([("scaler", scaler), ("model", m)])


def evaluate(pipe, Xte, yte, names, normal):
    yp = pipe.predict(Xte)
    m = compute_metrics(yte, yp, None, None, normal)
    rec = recall_score(yte, yp, average=None, labels=range(len(names)), zero_division=0)
    row = {"Accuracy": m["Accuracy"], "F1_macro": m["F1_macro"], "MCC": m["MCC"],
           "Min_class_recall": float(rec.min()), "Min_recall_class": names[int(rec.argmin())]}
    if normal is not None:
        row["False_Alarm_Rate"] = m["False_Alarm_Rate"]
        row["Detection_Rate"] = m["Detection_Rate"]
    for n, r in zip(names, rec):
        row[f"Recall[{n}]"] = float(r)
    return row


# -------------------------------------------------------------- experiments
def e1_balancing(X, labels, out):
    path = os.path.join(out, "e1_balancing.csv")
    if os.path.exists(path):
        log("E1 already done"); return
    rows = []
    for task in ("binary", "category"):
        y, names, normal = encode(labels, task)
        Xtr, Xte, ytr, yte = train_test_split(X.values, y, test_size=0.3, stratify=y, random_state=SEED)
        for v in ("No resampling", "SMOTE", "Random oversampling", "Class weighting"):
            log(f"E1 [{task}] {v}")
            t0 = time.perf_counter()
            pipe = fit_variant(v, Xtr, ytr)
            r = evaluate(pipe, Xte, yte, names, normal)
            rows.append({"Task": task, "Method": v, "Train_time_s": time.perf_counter() - t0, **r})
    pd.DataFrame(rows).to_csv(path, index=False, float_format="%.6f")


def e2_grouped_split(X, labels, out):
    path = os.path.join(out, "e2_grouped_split.csv")
    if os.path.exists(path):
        log("E2 already done"); return
    groups = pd.util.hash_pandas_object(X, index=False).values
    rows = []
    for task in ("binary", "category", "subcategory"):
        y, names, normal = encode(labels, task)
        idx = np.arange(len(y))
        # random stratified split (as in Experiment 1)
        tr_r, te_r = train_test_split(idx, test_size=0.3, stratify=y, random_state=SEED)
        # grouped stratified split: 3 of 10 folds (30 %) form the test set
        sgk = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=SEED)
        te_g = np.concatenate([te for i, (_, te) in enumerate(sgk.split(idx, y, groups)) if i < 3])
        tr_g = np.setdiff1d(idx, te_g)
        for split, tr, te in (("Random stratified", tr_r, te_r), ("Grouped by feature vector", tr_g, te_g)):
            shared = np.isin(groups[te], groups[tr]).mean()
            log(f"E2 [{task}] {split}: test flows whose vector is also in training = {shared:.2%}")
            pipe = models.fit_leakage_free("LightGBM", X.values[tr], y[tr], use_smote=True, smote_ratio=0.5)
            r = evaluate(pipe, X.values[te], y[te], names, normal)
            rows.append({"Task": task, "Split": split, "Test_size": len(te),
                         "Test_vectors_seen_in_training": float(shared), **r})
    pd.DataFrame(rows).to_csv(path, index=False, float_format="%.6f")


STREAM_CFG = {"chunk": 1000, "init_window": 20000, "retrain_every": 20000, "slide_window": 50000,
              "min_drift_window": 5000, "memory_per_class": 2000, "stream_model": "LightGBM"}


def e3_ddm_sensitivity(X, labels, ts, out, pairs=((1.5, 2.5), (2.0, 3.0), (2.5, 3.5), (3.0, 4.0))):
    path = os.path.join(out, "e3_ddm_sensitivity.csv")
    if os.path.exists(path):
        log("E3 already done"); return
    from sklearn.metrics import accuracy_score, f1_score
    y, names, _ = encode(labels, "category")
    order = exp_stream.build_stream(X, y, ts, names, "scenario", 200000)
    Xs, ys = X.values[order], y[order]
    # first position of every class in the stream = start of a sudden drift
    first = {names[c]: int(np.argmax(ys == c)) for c in np.unique(ys)}
    original = exp_stream.DDM
    rows = []
    try:
        for warn, drift in pairs:
            log(f"E3 DDM warning={warn} drift={drift}")
            exp_stream.DDM = lambda w=warn, d=drift: original(warn=w, drift=d)
            res, W = exp_stream.prequential(Xs, ys, names, STREAM_CFG)
            r = res["Drift-triggered (DDM)"]
            ytrue = ys[W:]
            row = {"Warning_sigma": warn, "Drift_sigma": drift,
                   "Prequential_Accuracy": accuracy_score(ytrue, r["pred"]),
                   "Prequential_F1_macro": f1_score(ytrue, r["pred"], average="macro", zero_division=0),
                   "Retrains": len(r["retrains"]), "Total_train_time_s": r["train_time"],
                   "Retrain_positions": " ".join(map(str, r["retrains"]))}
            for cls, pos in first.items():
                if pos < W:
                    continue
                after = [p for p in r["retrains"] if p > pos]
                row[f"Delay_flows[{cls}]"] = (after[0] - pos) if after else np.nan
            rows.append(row)
            pd.DataFrame(rows).to_csv(path + ".partial", index=False, float_format="%.6f")
    finally:
        exp_stream.DDM = original
    pd.DataFrame(rows).to_csv(path, index=False, float_format="%.6f")
    if os.path.exists(path + ".partial"):
        os.remove(path + ".partial")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", default="results_extra")
    p.add_argument("--backend", default="auto", choices=["auto", "sklearn", "lightgbm"])
    p.add_argument("--only", nargs="*", choices=["e1", "e2", "e3"], default=["e1", "e2", "e3"])
    p.add_argument("--sample", type=int, default=None, help="subsample (testing only)")
    p.add_argument("--force", action="store_true", help="rerun experiments even if results exist")
    a = p.parse_args()
    set_seed()
    models.configure(a.backend)
    out = ensure_dir(a.out)
    info = {"data_md5": file_md5(a.data), "code": code_fingerprint(), "sample": a.sample,
            "gradient_boosting_used": models.gbdt_name(), "smote_implementation": models.smote_name()}
    info_path = os.path.join(out, "run_info.json")
    old = json.load(open(info_path)) if os.path.exists(info_path) else None
    if a.force or old != info:
        if old is not None:
            log("Data, code or settings changed (or --force): previous results are recomputed")
        for f in ("e1_balancing.csv", "e2_grouped_split.csv", "e3_ddm_sensitivity.csv"):
            if os.path.exists(os.path.join(out, f)):
                os.remove(os.path.join(out, f))
    with open(info_path, "w") as f:
        json.dump(info, f, indent=2)
    log(f"Backend: {models.gbdt_name()} | SMOTE: {models.smote_name()}")
    X, labels, ts, _ = prepare(load_raw(a.data))
    if a.sample and len(X) > a.sample:
        keep = np.sort(np.random.default_rng(SEED).choice(len(X), a.sample, replace=False))
        X, labels = X.iloc[keep].reset_index(drop=True), labels.iloc[keep].reset_index(drop=True)
        ts = ts.iloc[keep].reset_index(drop=True) if ts is not None else None
    if "e1" in a.only:
        e1_balancing(X, labels, out)
    if "e2" in a.only:
        e2_grouped_split(X, labels, out)
    if "e3" in a.only:
        e3_ddm_sensitivity(X, labels, ts, out)
    log(f"Done. Results in {os.path.abspath(out)}")


if __name__ == "__main__":
    main()
