"""Experiment 2 - why did the original thesis obtain 100 % accuracy?

Ablation of the evaluation protocol.  Each row switches on ONE source of
leakage relative to the corrected protocol, and row A switches all of them on
(this mirrors the pipeline described in the original Chapter 4):

  A  Original-style : identifiers kept + duplicates kept + SMOTE before split
  B  Corrected      : identifiers dropped + duplicates removed + SMOTE on train only
  B+ids             : corrected, but identifier columns (IP, ports, Flow_ID, time) kept
  B+dups            : corrected, but duplicate flows kept
  B+smote_first     : corrected, but SMOTE applied to the whole data before splitting
"""
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from .common import SEED, PALETTE, INK_2, ensure_dir, log, setup_matplotlib
from .data import prepare
from .exp_batch import encode
from .metrics import compute_metrics
from .models import display_name, fit_leakage_free, make_model, smote

PROTOCOLS = {
    "A: original-style (all leaks)": dict(keep_ids=True, keep_ports=True, dedup=False, smote_first=True),
    "B: corrected": dict(keep_ids=False, keep_ports=False, dedup=True, smote_first=False),
    "B + identifiers kept": dict(keep_ids=True, keep_ports=True, dedup=True, smote_first=False),
    "B + duplicates kept": dict(keep_ids=False, keep_ports=False, dedup=False, smote_first=False),
    "B + SMOTE before split": dict(keep_ids=False, keep_ports=False, dedup=True, smote_first=True),
}


def _evaluate(df_raw, proto, task, model_name, cfg):
    X, labels, _, rep = prepare(df_raw, keep_ids=proto["keep_ids"], keep_ports=proto["keep_ports"],
                                drop_duplicates=proto["dedup"])
    y, names, normal = encode(labels, task)
    Xv = X.values
    if proto["smote_first"]:
        # flawed order: scale + oversample everything, THEN split
        Xs = MinMaxScaler().fit_transform(Xv).astype(np.float32)
        Xs, ys = smote(Xs, y, ratio=cfg["smote_ratio"])
        Xtr, Xte, ytr, yte = train_test_split(Xs, ys, test_size=0.3, stratify=ys, random_state=SEED)
        model = make_model(model_name).fit(Xtr, ytr)
        yp = model.predict(Xte)
        imp_model = model
    else:
        Xtr, Xte, ytr, yte = train_test_split(Xv, y, test_size=0.3, stratify=y, random_state=SEED)
        pipe = fit_leakage_free(model_name, Xtr, ytr, use_smote=cfg["smote"],
                                smote_ratio=cfg["smote_ratio"], knn_cap=cfg["knn_cap"])
        yp = pipe.predict(Xte)
        imp_model = pipe.named_steps["model"]
    m = compute_metrics(yte, yp, normal_label=normal)
    imp = None
    if hasattr(imp_model, "feature_importances_"):
        imp = pd.Series(imp_model.feature_importances_, index=X.columns).sort_values(ascending=False)
    return m, imp, rep


def plot_importance(imp, title, path, id_like):
    plt = setup_matplotlib()
    top = imp.head(15)[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = [PALETTE[1] if c in id_like else PALETTE[0] for c in top.index]
    ax.barh(top.index, top.values / top.values.sum() * 100, color=colors, height=0.7)
    ax.set_xlabel("Share of importance among top-15 features (%)")
    ax.set_title(title)
    ax.grid(axis="y", visible=False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=PALETTE[1], label="identifier / port / time column"),
                       Patch(color=PALETTE[0], label="behavioural flow feature")],
              loc="lower right", fontsize=8)
    fig.savefig(path)
    plt.close(fig)


def run(df_raw, out_root, cfg, models=("LightGBM", "RandomForest"), tasks=None, max_rows=None):
    out = ensure_dir(os.path.join(out_root, "leakage"))
    if max_rows and len(df_raw) > max_rows:
        from .data import column_roles
        lab = list(column_roles(df_raw)["label"].values())[-1]
        frac = max_rows / len(df_raw)
        # explicit per-class sampling: keeps every column on all pandas versions
        # (groupby.apply drops the grouping column on pandas >= 3)
        parts = [g.sample(max(2, int(len(g) * frac)), random_state=SEED)
                 for _, g in df_raw.groupby(lab, sort=True)]
        df_raw = pd.concat(parts)
    tasks = tasks or [t for t in ("binary", "category") if t in cfg["tasks"]]
    rows = []
    for task in tasks:
        for pname, proto in PROTOCOLS.items():
            for mname in models:
                key = f"leakage_{task}_{pname.split(':')[0].replace(' ', '')}_{mname}"
                hit = cfg["cache"].get(key)
                if hit is None:
                    log(f"[leakage] {task} | {pname} | {mname}")
                    m, imp, rep = _evaluate(df_raw, proto, task, mname, cfg)
                    rep = {k: rep[k] for k in ("rows_final", "dropped_identifier_columns",
                                               "dropped_port_columns")}
                    hit = cfg["cache"].put(key, (m, imp, rep))
                else:
                    log(f"[leakage] {task} | {pname} | {mname}: loaded from cache")
                m, imp, rep = hit
                rows.append({"Task": task, "Protocol": pname, "Model": display_name(mname),
                             "Rows_used": rep["rows_final"], **m})
                if pname.startswith("A") and imp is not None and mname == "RandomForest":
                    imp.to_csv(os.path.join(out, f"importance_original_{task}.csv"))
                    id_like = set(rep["dropped_identifier_columns"]) | set(rep["dropped_port_columns"])
                    id_like |= {c for c in imp.index if any(s in c.lower() for s in
                                ("ip", "port", "flow_id", "timestamp"))}
                    plot_importance(imp, f"Top features under the original-style protocol ({task})",
                                    os.path.join(out, f"importance_original_{task}.png"), id_like)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "leakage_ablation.csv"), index=False, float_format="%.6f")
    _plot(df, out)
    return df


def _plot(df, out):
    plt = setup_matplotlib()
    for task, d in df.groupby("Task"):
        piv = d.pivot(index="Protocol", columns="Model", values="F1_macro").reindex(list(PROTOCOLS))
        fig, ax = plt.subplots(figsize=(8, 3.8))
        y = np.arange(len(piv))
        k = piv.shape[1]
        h = 0.8 / k
        for i, col in enumerate(piv.columns):
            vals = piv[col].values * 100
            ax.barh(y + (i - (k - 1) / 2) * h, vals, height=h * 0.9, color=PALETTE[i], label=col)
            for yy, v in zip(y + (i - (k - 1) / 2) * h, vals):
                ax.text(v + 0.2, yy, f"{v:.2f}", va="center", fontsize=7.5, color=INK_2)
        ax.set_yticks(y, piv.index)
        ax.invert_yaxis()
        ax.set_xlim(max(0, np.nanmin(piv.values) * 100 - 5), 101.2)
        ax.set_xlabel("Macro F1-score on the test split (%)")
        ax.set_title(f"Effect of evaluation-protocol leakage ({task} task)", pad=22)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=k, fontsize=8)
        ax.grid(axis="y", visible=False)
        fig.savefig(os.path.join(out, f"leakage_{task}.png"))
        plt.close(fig)
