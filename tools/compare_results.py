"""Compare a new run with the reference results, number by number.

    python tools/compare_results.py results_reference results
    python tools/compare_results.py results_reference results_lgbm --tol 0.01

Every metric is listed with the reference value, the new value and the
difference.  A row is OK when |difference| <= tol (default 0.002 = 0.2
percentage points).  With --backend sklearn and the same library versions the
differences should be ~0; other versions of scikit-learn, or the lightgbm
back-end, give small differences that are expected.
Writes <new>/comparison_with_reference.csv.
"""
import argparse
import json
import os
import sys

import pandas as pd

GBDT = {"HistGB (LightGBM-style)": "GBDT", "LightGBM": "GBDT"}


def _load(path):
    return pd.read_csv(path) if os.path.exists(path) else None


def _cmp(rows, section, ref, new, keys, metrics):
    if ref is None or new is None:
        rows.append({"Section": section, "Item": "(missing in one of the runs)", "Metric": "-",
                     "Reference": None, "New": None, "Diff": None})
        return
    for df in (ref, new):
        if "Model" in df:
            df["Model"] = df["Model"].replace(GBDT)
    m = ref.merge(new, on=keys, suffixes=("_ref", "_new"), how="outer")
    for _, r in m.iterrows():
        item = " | ".join(str(r[k]) for k in keys)
        for met in metrics:
            a, b = r.get(f"{met}_ref"), r.get(f"{met}_new")
            rows.append({"Section": section, "Item": item, "Metric": met, "Reference": a, "New": b,
                         "Diff": None if pd.isna(a) or pd.isna(b) else b - a})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("reference")
    ap.add_argument("new")
    ap.add_argument("--tol", type=float, default=0.002)
    a = ap.parse_args()
    R, N = a.reference, a.new
    rows = []

    r = json.load(open(os.path.join(R, "data_report.json")))
    n = json.load(open(os.path.join(N, "data_report.json")))
    for k in ("rows_raw", "duplicate_rows_removed", "rows_final", "n_features"):
        rows.append({"Section": "data", "Item": k, "Metric": "count", "Reference": r.get(k),
                     "New": n.get(k), "Diff": (n.get(k) or 0) - (r.get(k) or 0)})

    for t in ("binary", "category", "subcategory"):
        _cmp(rows, f"holdout {t}", _load(f"{R}/batch/holdout_{t}.csv"), _load(f"{N}/batch/holdout_{t}.csv"),
             ["Model"], ["Accuracy", "F1_macro", "MCC"])
        _cmp(rows, f"cv {t}", _load(f"{R}/batch/cv_summary_{t}.csv"), _load(f"{N}/batch/cv_summary_{t}.csv"),
             ["Model"], ["Accuracy_mean", "F1_macro_mean"])
    _cmp(rows, "leakage", _load(f"{R}/leakage/leakage_ablation.csv"), _load(f"{N}/leakage/leakage_ablation.csv"),
         ["Task", "Protocol", "Model"], ["Accuracy", "F1_macro"])
    _cmp(rows, "features", _load(f"{R}/features/feature_selection_binary.csv"),
         _load(f"{N}/features/feature_selection_binary.csv"), ["Model", "k_features"], ["F1_macro"])
    _cmp(rows, "stream", _load(f"{R}/stream/stream_summary.csv"), _load(f"{N}/stream/stream_summary.csv"),
         ["Task", "Stream", "Strategy"], ["Prequential_Accuracy", "Prequential_F1_macro"])

    df = pd.DataFrame(rows)
    df["Status"] = ["missing" if pd.isna(d) else ("OK" if abs(d) <= (0 if s == "data" else a.tol) else "DIFF")
                    for d, s in zip(df["Diff"], df["Section"])]
    df.to_csv(os.path.join(N, "comparison_with_reference.csv"), index=False, float_format="%.6f")

    pd.set_option("display.width", 200, "display.max_rows", 500, "display.max_colwidth", 60)
    show = df.copy()
    for c in ("Reference", "New", "Diff"):
        show[c] = show[c].map(lambda v: "" if pd.isna(v) else (f"{v:,.0f}" if abs(v) >= 2 else f"{v:.4f}"))
    print(show.to_string(index=False))
    counts = df["Status"].value_counts().to_dict()
    print(f"\nSummary: {counts}   (tolerance {a.tol:.3f} = {a.tol*100:.1f} percentage points)")
    worst = df.dropna(subset=["Diff"]).query("Section != 'data'")
    if len(worst):
        w = worst.loc[worst["Diff"].abs().idxmax()]
        print(f"Largest difference: {w['Section']} / {w['Item']} / {w['Metric']}: {w['Diff']:+.4f}")
    print(f"Saved: {os.path.join(N, 'comparison_with_reference.csv')}")


if __name__ == "__main__":
    sys.exit(main())
