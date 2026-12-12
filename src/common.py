"""Shared utilities: reproducibility, timing, I/O, plotting style."""
import json
import os
import pickle
import random
import time
from contextlib import contextmanager

import numpy as np

SEED = 42

# Categorical colours (fixed order, colour-blind validated) used by every figure
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
           "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


@contextmanager
def timer():
    """Usage:  with timer() as t: ...;  t()  -> elapsed seconds."""
    start = time.perf_counter()
    elapsed = {"v": None}
    yield lambda: elapsed["v"] if elapsed["v"] is not None else time.perf_counter() - start
    elapsed["v"] = time.perf_counter() - start


def model_size_kb(model) -> float:
    return len(pickle.dumps(model)) / 1024.0


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=float)


class Cache:
    """Tiny on-disk cache so an interrupted run (e.g. a Colab disconnect) can be
    restarted with the same command and continues where it stopped.
    Each finished unit of work (one model, one fold, one protocol, ...) is saved
    as soon as it is done.  `enabled=False` recomputes everything."""

    def __init__(self, root, enabled=True):
        self.root, self.enabled = root, enabled
        if enabled:
            os.makedirs(root, exist_ok=True)

    def _path(self, key):
        safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in key)
        return os.path.join(self.root, safe + ".pkl")

    def get(self, key):
        p = self._path(key)
        if self.enabled and os.path.exists(p):
            with open(p, "rb") as f:
                return pickle.load(f)
        return None

    def put(self, key, obj):
        if not self.enabled:
            return obj
        p = self._path(key)
        with open(p + ".tmp", "wb") as f:
            pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(p + ".tmp", p)  # atomic: a crash never leaves a half-written file
        return obj


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 300, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
        "axes.edgecolor": INK_2, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK_2, "ytick.color": INK_2,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "legend.frameon": False,
        "lines.linewidth": 2.0,
    })
    return plt
