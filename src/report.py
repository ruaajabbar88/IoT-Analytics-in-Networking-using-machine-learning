"""Collect every result table into one Markdown file (RESULTS_SUMMARY.md)."""
import glob
import json
import os

import pandas as pd


def md_table(df, pct_cols=(), digits=4):
    df = df.copy()
    for c in df.columns:
        if c in pct_cols:
            df[c] = df[c].map(lambda v: f"{v*100:.2f}%" if pd.notna(v) else "-")
        elif pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].map(lambda v: f"{v:.{digits}f}" if pd.notna(v) else "-")
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


PCT = ["Accuracy", "Balanced_Accuracy", "Precision_macro", "Recall_macro", "F1_macro",
       "F1_weighted", "ROC_AUC", "False_Alarm_Rate", "Detection_Rate",
       "Prequential_Accuracy", "Prequential_F1_macro", "Worst_chunk_accuracy"]


def write_summary(out):
    L = ["# Results summary (generated automatically by run_all.py)\n"]
    env_p = os.path.join(out, "environment.json")
    if os.path.exists(env_p):
        env = json.load(open(env_p))
        L.append(f"Gradient boosting used: **{env['gradient_boosting_used']}**, "
                 f"SMOTE: {env['smote_implementation']}.\n")
    rep = json.load(open(os.path.join(out, "data_report.json")))
    L.append("## Data cleaning\n")
    for k in ("rows_raw", "rows_with_nan_or_inf_removed", "duplicate_rows_removed",
              "rows_with_identical_features_different_label", "rows_final", "subsampled_to", "n_features"):
        if k in rep:
            L.append(f"- {k}: {rep[k]:,}")
    L.append(f"- identifier columns dropped: {', '.join(rep.get('dropped_identifier_columns', []))}")
    L.append(f"- port columns dropped: {', '.join(rep.get('dropped_port_columns', []))}")
    for k in ("ambiguous_rows_per_task", "accuracy_ceiling_after_dedup"):
        if k in rep:
            L.append(f"- {k}: " + ", ".join(f"{t}={v}" for t, v in rep[k].items()))
    L.append(f"- constant columns dropped: {', '.join(rep.get('constant_columns_removed', [])) or 'none'}\n")

    for f in sorted(glob.glob(os.path.join(out, "batch", "holdout_*.csv"))):
        task = os.path.basename(f)[8:-4]
        df = pd.read_csv(f)
        keep = ["Model", "Accuracy", "Precision_macro", "Recall_macro", "F1_macro", "MCC",
                "ROC_AUC", "False_Alarm_Rate", "Train_time_s", "Inference_ms_per_1k", "Model_size_KB"]
        L.append(f"## Hold-out test results - {task} task\n")
        L.append(md_table(df[[c for c in keep if c in df]], PCT) + "\n")
        cv = os.path.join(out, "batch", f"cv_summary_{task}.csv")
        if os.path.exists(cv):
            c = pd.read_csv(cv)
            c["Accuracy (mean ± std)"] = [f"{m*100:.2f} ± {s*100:.2f}" for m, s in zip(c.Accuracy_mean, c.Accuracy_std)]
            c["Macro-F1 (mean ± std)"] = [f"{m*100:.2f} ± {s*100:.2f}" for m, s in zip(c.F1_macro_mean, c.F1_macro_std)]
            L.append(f"### Cross-validation - {task} task\n")
            L.append(md_table(c[["Model", "Accuracy (mean ± std)", "Macro-F1 (mean ± std)"]]) + "\n")
    bs = os.path.join(out, "batch", "batch_summary.json")
    if os.path.exists(bs):
        L.append("### McNemar test (best vs. second-best model, hold-out)\n")
        for t, v in json.load(open(bs)).items():
            s = v.get("mcnemar_best_vs_second")
            if s:
                L.append(f"- {t}: {s['model_A']} vs {s['model_B']}: chi2={s['chi2']:.3f}, "
                         f"p={s['p_value']:.4g} (n01={s['n01']}, n10={s['n10']})")
        L.append("")
    lk = os.path.join(out, "leakage", "leakage_ablation.csv")
    if os.path.exists(lk):
        df = pd.read_csv(lk)
        L.append("## Leakage ablation (why 100 % appeared)\n")
        L.append(md_table(df[["Task", "Protocol", "Model", "Rows_used", "Accuracy", "F1_macro", "MCC"]], PCT) + "\n")
    for f in sorted(glob.glob(os.path.join(out, "features", "feature_selection_*.csv"))):
        df = pd.read_csv(f)
        L.append(f"## Feature selection ({os.path.basename(f)[18:-4]})\n")
        L.append(md_table(df, PCT) + "\n")
    st = os.path.join(out, "stream", "stream_summary.csv")
    if os.path.exists(st):
        df = pd.read_csv(st)
        L.append("## Stream learning (prequential)\n")
        L.append(md_table(df[["Task", "Stream", "Strategy", "Prequential_Accuracy", "Prequential_F1_macro",
                              "Worst_chunk_accuracy", "Retrains", "Total_train_time_s"]], PCT) + "\n")
    with open(os.path.join(out, "RESULTS_SUMMARY.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L))
