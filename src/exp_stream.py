"""Experiment 4 - dynamic data-stream analytics under concept drift.

Prequential ("test-then-train") evaluation: the stream is processed in chunks;
every chunk is first PREDICTED by the current model and only afterwards made
available for learning.  This is the standard protocol for stream learning and
replaces the single static accuracy figure of the original Section 4.4.

Stream orders
  time     : flows sorted by their capture Timestamp (real order of IoTID20 -
             attacks were captured in separate sessions, so new attack types
             appear over time = real concept drift)
  scenario : controlled scenario - attack families are introduced one after
             another (sudden drift), normal traffic present throughout

Strategies compared
  Static           : trained once on the initial window, never updated
  Periodic         : retrained every `retrain_every` flows on a sliding window
  Drift-triggered  : retrained only when the DDM drift detector fires
  Online SGD       : incremental linear model updated after every chunk
"""
import os
import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

from .common import SEED, PALETTE, INK_2, ensure_dir, log, setup_matplotlib
from .exp_batch import encode
from .models import make_model, display_name, stratified_cap


class DDM:
    """Drift Detection Method (Gama et al., 2004) on the 0/1 error stream.
    `floor` avoids alarms caused by a single error when the error rate is ~0."""

    def __init__(self, min_n=30, warn=2.0, drift=3.0, floor=0.01):
        self.min_n, self.warn, self.drift, self.floor = min_n, warn, drift, floor
        self.reset()

    def reset(self):
        self.n, self.p = 0, 0.0
        self.pmin = self.smin = self.psmin = np.inf

    def update(self, err):
        self.n += 1
        self.p += (err - self.p) / self.n
        s = np.sqrt(self.p * (1 - self.p) / self.n)
        if self.n < self.min_n:
            return 0
        if self.p + s < self.psmin:
            self.pmin, self.smin, self.psmin = self.p, s, self.p + s
        if self.p + s > self.psmin + max(self.drift * self.smin, self.floor):
            return 2
        if self.p + s > self.psmin + max(self.warn * self.smin, self.floor / 2):
            return 1
        return 0


def _signed_log(X):
    return np.sign(X) * np.log1p(np.abs(X))


def build_stream(X, y, ts, names, mode, max_rows, seed=SEED):
    rng = np.random.default_rng(seed)
    idx_all = np.arange(len(y))
    if max_rows and len(y) > max_rows:
        idx_all = np.sort(stratified_cap(idx_all.reshape(-1, 1), y, max_rows)[0].ravel())
    if mode == "time":
        if ts is None:
            return None
        t = ts.values[idx_all]
        order = idx_all[np.argsort(t, kind="stable")]
        return order
    # scenario: introduce attack classes one by one
    normal = names.index("Normal") if "Normal" in names else None
    attacks = [c for c in range(len(names)) if c != normal]
    P = len(attacks)
    phases = [[] for _ in range(P)]
    yy = y[idx_all]
    for i, a in enumerate(attacks):
        part = rng.permutation(idx_all[yy == a])
        for j, chunk in enumerate(np.array_split(part, P - i)):
            phases[i + j].append(chunk)
    if normal is not None:
        part = rng.permutation(idx_all[yy == normal])
        for j, chunk in enumerate(np.array_split(part, P)):
            phases[j].append(chunk)
    return np.concatenate([rng.permutation(np.concatenate(p)) for p in phases])


def _fit(name, X, y):
    if len(np.unique(y)) < 2:
        return None
    m = make_model(name)
    if hasattr(m, "n_estimators") and name == "LightGBM":
        m.set_params(n_estimators=150)
    elif name == "LightGBM":
        m.set_params(max_iter=150)
    return m.fit(X, y)


def prequential(Xs, ys, names, cfg):
    B = cfg["chunk"]
    # short streams (quick tests): initial window = at most 20 % of the stream
    W = min(cfg["init_window"], max(B, int(0.2 * len(ys)) // B * B))
    cfg = dict(cfg, retrain_every=min(cfg["retrain_every"], max(B, len(ys) // 10)))
    # make sure the initial window contains at least two classes
    while len(np.unique(ys[:W])) < 2 and W < len(ys) // 2:
        W += B
    base = cfg["stream_model"]
    classes = np.arange(len(names))
    res = {k: {"pred": [], "retrains": [], "train_time": 0.0}
           for k in ("Static", "Periodic", "Drift-triggered (DDM)", "Online SGD")}

    def timed_fit(key, X, y):
        t0 = time.perf_counter()
        m = _fit(base, X, y)
        res[key]["train_time"] += time.perf_counter() - t0
        return m

    models = {k: timed_fit(k, Xs[:W], ys[:W]) for k in ("Static", "Periodic", "Drift-triggered (DDM)")}
    scaler = StandardScaler().fit(_signed_log(Xs[:W]))
    sgd = make_model("SGD")
    t0 = time.perf_counter()
    sgd.partial_fit(scaler.transform(_signed_log(Xs[:W])), ys[:W], classes=classes)
    res["Online SGD"]["train_time"] += time.perf_counter() - t0

    # class-balanced rehearsal memory: up to `memory_per_class` past flows of every
    # class seen so far are added to each retraining window, so a window that
    # contains a single class (long attack campaigns) can still train a model
    rng = np.random.default_rng(SEED)
    cap = cfg.get("memory_per_class", 2000)
    memory = {}

    def remember(lo, hi):
        for c in np.unique(ys[lo:hi]):
            idx = lo + np.flatnonzero(ys[lo:hi] == c)
            pool = np.concatenate([memory.get(c, np.empty(0, int)), idx])
            memory[c] = pool if len(pool) <= cap else rng.choice(pool, cap, replace=False)

    def train_set(lo, hi):
        mem = np.concatenate(list(memory.values())) if memory else np.empty(0, int)
        mem = mem[(mem < lo) | (mem >= hi)]
        idx = np.concatenate([np.arange(lo, hi), mem])
        return Xs[idx], ys[idx]

    remember(0, W)
    ddm, warn_start = DDM(), None
    last_periodic = W
    for start in range(W, len(ys), B):
        end = min(start + B, len(ys))
        Xc, yc = Xs[start:end], ys[start:end]
        # ---- test
        for k in ("Static", "Periodic", "Drift-triggered (DDM)"):
            res[k]["pred"].append(models[k].predict(Xc))
        Xc_s = scaler.transform(_signed_log(Xc))
        res["Online SGD"]["pred"].append(sgd.predict(Xc_s))
        # ---- then train
        t0 = time.perf_counter()
        sgd.partial_fit(Xc_s, yc)
        res["Online SGD"]["train_time"] += time.perf_counter() - t0

        remember(start, end)
        if end - last_periodic >= cfg["retrain_every"]:
            lo = max(0, end - cfg["slide_window"])
            m = timed_fit("Periodic", *train_set(lo, end))
            if m is not None:
                models["Periodic"] = m
                res["Periodic"]["retrains"].append(end)
            last_periodic = end

        errs = (res["Drift-triggered (DDM)"]["pred"][-1] != yc).astype(float)
        for i, e in enumerate(errs):
            st = ddm.update(e)
            if st == 1 and warn_start is None:
                warn_start = start + i
            elif st == 0:
                warn_start = None
            elif st == 2:
                lo = warn_start if warn_start is not None else end - cfg["init_window"]
                lo = max(0, min(lo, end - cfg["min_drift_window"]))
                m = timed_fit("Drift-triggered (DDM)", *train_set(lo, end))
                if m is not None:
                    models["Drift-triggered (DDM)"] = m
                    res["Drift-triggered (DDM)"]["retrains"].append(end)
                ddm.reset()
                warn_start = None
                break
    for k in res:
        res[k]["pred"] = np.concatenate(res[k]["pred"])
    return res, W


def run(X, labels, ts, out_root, cfg):
    out = ensure_dir(os.path.join(out_root, "stream"))
    summaries = []
    for task in cfg["stream_tasks"]:
        if task not in labels.columns:
            continue
        y, names, normal = encode(labels, task)
        for mode in cfg["stream_modes"]:
            order = build_stream(X, y, ts, names, mode, cfg["stream_max"])
            if order is None:
                log(f"[stream] no timestamps - skipping mode '{mode}'")
                continue
            hit = cfg["cache"].get(f"stream_{task}_{mode}")
            if hit is None:
                log(f"[stream] task={task} mode={mode} n={len(order):,}")
                Xs, ys = X.values[order], y[order]
                res, W = prequential(Xs, ys, names, cfg)
                ytrue = ys[W:]
                B = cfg["chunk"]
                curve = {"position": np.arange(W, len(ys), B)[: int(np.ceil((len(ys) - W) / B))]}
                rows = []
                for k, r in res.items():
                    p = r["pred"]
                    curve[k] = [accuracy_score(ytrue[i:i + B], p[i:i + B]) for i in range(0, len(ytrue), B)]
                    rows.append({"Task": task, "Stream": mode, "Strategy": k,
                                 "Base_model": display_name(cfg["stream_model"]) if k != "Online SGD" else "SGD (log-loss)",
                                 "Prequential_Accuracy": accuracy_score(ytrue, p),
                                 "Prequential_F1_macro": f1_score(ytrue, p, average="macro", zero_division=0),
                                 "Worst_chunk_accuracy": float(np.min(curve[k])),
                                 "Retrains": len(r["retrains"]),
                                 "Total_train_time_s": r["train_time"],
                                 "Initial_window": W, "Stream_length": len(ys)})
                comp = pd.crosstab(np.arange(len(ys)) // B,
                                   pd.Categorical([names[i] for i in ys], categories=names))
                hit = cfg["cache"].put(f"stream_{task}_{mode}", {
                    "curve": pd.DataFrame(curve), "rows": rows, "comp": comp, "B": B, "W": W,
                    "ddm_retrains": res["Drift-triggered (DDM)"]["retrains"]})
            else:
                log(f"[stream] task={task} mode={mode}: loaded from cache")
            summaries += hit["rows"]
            hit["curve"].to_csv(os.path.join(out, f"curve_{task}_{mode}.csv"), index=False, float_format="%.5f")
            _plot(hit["curve"], hit["ddm_retrains"], hit["comp"], hit["B"], hit["W"], names, task, mode, out)
    df = pd.DataFrame(summaries)
    df.to_csv(os.path.join(out, "stream_summary.csv"), index=False, float_format="%.6f")
    return df


def _plot(cdf, ddm_retrains, comp, B, W, names, task, mode, out):
    plt = setup_matplotlib()
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True,
                                  gridspec_kw={"height_ratios": [3, 1.2]})
    strategies = [c for c in cdf.columns if c != "position"]
    win = max(1, len(cdf) // 60)
    for i, k in enumerate(strategies):
        ax.plot(cdf["position"], pd.Series(cdf[k]).rolling(win, min_periods=1).mean() * 100,
                color=PALETTE[i], lw=1.8, label=k,
                ls="--" if k == "Static" else "-", zorder=3 if k == "Static" else 2)
    for x in ddm_retrains:
        ax.axvline(x, color=PALETTE[2], lw=0.6, ls=":", alpha=0.8)
    ax.axvline(W, color=INK_2, lw=1, ls="--")
    ax.text(W, ax.get_ylim()[0] + 1, " end of initial training window", fontsize=7.5, color=INK_2)
    ax.set_ylabel(f"Accuracy per chunk (%)\n(rolling mean of {win})")
    ax.set_title(f"Prequential accuracy under concept drift - {task} task, '{mode}' stream "
                 f"(dotted: DDM retrains)")
    ax.legend(loc="lower left", fontsize=8, ncol=2)
    share = comp.div(comp.sum(axis=1), axis=0)
    xs = share.index.values * B
    ax2.stackplot(xs, share.T.values * 100, colors=PALETTE[: share.shape[1]],
                  labels=list(share.columns), edgecolor="white", linewidth=0.3)
    ax2.set_ylabel("Class mix (%)")
    ax2.set_xlabel("Position in stream (flows)")
    ax2.set_ylim(0, 100)
    ax2.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=7)
    fig.savefig(os.path.join(out, f"stream_{task}_{mode}.png"))
    plt.close(fig)
