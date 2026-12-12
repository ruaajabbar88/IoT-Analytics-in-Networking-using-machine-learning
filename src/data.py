"""Loading and cleaning of the IoTID20 dataset.

Key corrections compared with the original thesis pipeline:
  * identifier columns (Flow_ID, IPs, ports, Timestamp) are removed, because they
    identify the testbed machines / capture session rather than traffic behaviour
    and let a model "memorise" the answer (shortcut learning);
  * +/-inf and NaN values are removed;
  * constant columns are removed;
  * exact duplicate flows are removed, so the same flow cannot appear in both the
    training and the test set (a major source of inflated ~100% accuracy).
"""
import re

import numpy as np
import pandas as pd

from .common import log

# canonical name -> list of accepted spellings (after normalisation)
ID_COLUMNS = {
    "flow_id": ["flow_id", "flowid"],
    "src_ip": ["src_ip", "source_ip"],
    "dst_ip": ["dst_ip", "destination_ip"],
    "timestamp": ["timestamp"],
}
PORT_COLUMNS = {
    "src_port": ["src_port", "source_port"],
    "dst_port": ["dst_port", "destination_port"],
}
LABEL_COLUMNS = {
    "binary": ["label"],
    "category": ["cat", "category"],
    "subcategory": ["sub_cat", "subcategory", "sub_category"],
}
TASKS = ["binary", "category", "subcategory"]


def _norm(name: str) -> str:
    return re.sub(r"[^0-9a-z/]+", "_", str(name).strip().lower()).strip("_")


def _find(df, spellings):
    lookup = {_norm(c): c for c in df.columns}
    for s in spellings:
        if s in lookup:
            return lookup[s]
    return None


def load_raw(path, nrows=None):
    log(f"Reading {path} ...")
    if str(path).lower().endswith(".zip"):
        df = pd.read_csv(path, low_memory=False, nrows=nrows, compression="zip")
    else:
        df = pd.read_csv(path, low_memory=False, nrows=nrows)
    df.columns = [str(c).strip() for c in df.columns]
    log(f"Raw shape: {df.shape}")
    return df


def column_roles(df):
    roles = {"id": {}, "port": {}, "label": {}}
    for k, sp in ID_COLUMNS.items():
        c = _find(df, sp)
        if c is not None:
            roles["id"][k] = c
    for k, sp in PORT_COLUMNS.items():
        c = _find(df, sp)
        if c is not None:
            roles["port"][k] = c
    for k, sp in LABEL_COLUMNS.items():
        c = _find(df, sp)
        if c is not None:
            roles["label"][k] = c
    if not roles["label"]:
        raise ValueError("No label column (Label / Cat / Sub_Cat) found in the CSV.")
    return roles


def parse_timestamp(series):
    """IoTID20 uses e.g. '25/07/2019 03:25:53 AM'. Try day-first formats."""
    for fmt in ("%d/%m/%Y %I:%M:%S %p", "%d/%m/%Y %H:%M:%S", "%d/%m/%Y %H:%M"):
        ts = pd.to_datetime(series, format=fmt, errors="coerce")
        if ts.notna().mean() > 0.9:
            return ts
    return pd.to_datetime(series, errors="coerce", dayfirst=True)


def prepare(df, keep_ids=False, keep_ports=False, drop_duplicates=True):
    """Return (X, labels, timestamps, report).

    X          : float32 DataFrame of behavioural flow features
    labels     : DataFrame with columns among binary/category/subcategory (strings)
    timestamps : pd.Series of datetimes (or None) aligned with X, for stream ordering
    report     : dict describing every cleaning step (goes into the thesis)
    """
    roles = column_roles(df)
    report = {"rows_raw": int(len(df)), "cols_raw": int(df.shape[1])}

    labels = pd.DataFrame({k: df[c].astype(str).str.strip() for k, c in roles["label"].items()})
    ts = parse_timestamp(df[roles["id"]["timestamp"]]) if "timestamp" in roles["id"] else None

    drop = list(roles["label"].values())
    if not keep_ids:
        drop += list(roles["id"].values())
    if not keep_ports:
        drop += list(roles["port"].values())
    X = df.drop(columns=[c for c in drop if c in df.columns])

    # identifiers kept on purpose (leakage experiment): encode strings as integer codes
    for c in X.columns:
        if not pd.api.types.is_numeric_dtype(X[c]):
            num = pd.to_numeric(X[c], errors="coerce")
            if num.notna().mean() > 0.99:
                X[c] = num
            else:
                X[c] = X[c].astype("category").cat.codes
    X = X.astype(np.float64).replace([np.inf, -np.inf], np.nan)

    bad = X.isna().any(axis=1)
    report["rows_with_nan_or_inf_removed"] = int(bad.sum())
    X, labels = X.loc[~bad], labels.loc[~bad]
    ts = ts.loc[~bad] if ts is not None else None

    const = [c for c in X.columns if X[c].nunique(dropna=False) <= 1]
    report["constant_columns_removed"] = const
    X = X.drop(columns=const)

    if drop_duplicates:
        key = pd.concat([X, labels], axis=1)
        dup = key.duplicated(keep="first")
        report["duplicate_rows_removed"] = int(dup.sum())
        X, labels = X.loc[~dup], labels.loc[~dup]
        ts = ts.loc[~dup] if ts is not None else None
        # after removing exact duplicates, any remaining repeated feature vector
        # must carry a different label -> irreducible ambiguity (reported only)
        report["rows_with_identical_features_different_label"] = int(
            X.duplicated(keep=False).sum())
        h = pd.util.hash_pandas_object(X, index=False).values
        report["ambiguous_rows_per_task"] = {
            t: int(labels[t].groupby(h).transform("nunique").gt(1).sum()) for t in labels.columns}
    else:
        report["duplicate_rows_removed"] = 0

    X = X.astype(np.float32).reset_index(drop=True)
    labels = labels.reset_index(drop=True)
    ts = ts.reset_index(drop=True) if ts is not None else None

    report["rows_final"] = int(len(X))
    report["n_features"] = int(X.shape[1])
    report["dropped_identifier_columns"] = [] if keep_ids else list(roles["id"].values())
    report["dropped_port_columns"] = [] if keep_ports else list(roles["port"].values())
    report["class_distribution"] = {t: labels[t].value_counts().to_dict() for t in labels.columns}
    log(f"Clean shape: {X.shape}  (duplicates removed: {report['duplicate_rows_removed']})")
    return X, labels, ts, report
