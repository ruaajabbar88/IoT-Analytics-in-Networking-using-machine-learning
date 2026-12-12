"""Model zoo, SMOTE and the leakage-free training routine.

Two interchangeable back-ends (chosen with run_all.py --backend):
  * "lightgbm" : LightGBM + imbalanced-learn SMOTE   (pip install lightgbm imbalanced-learn)
  * "sklearn"  : scikit-learn HistGradientBoostingClassifier (the same
                 histogram-based gradient-boosting idea as LightGBM) + the
                 built-in SMOTE below.  The reference results in
                 results_reference/ were produced with this back-end, so use it
                 to reproduce them exactly.
The back-end actually used is written to results/environment.json.
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.tree import DecisionTreeClassifier

from .common import SEED

try:
    import lightgbm as lgb
    HAS_LGBM = True
except ImportError:  # pragma: no cover
    HAS_LGBM = False

try:
    from imblearn.over_sampling import SMOTE as _ImbSMOTE
    HAS_IMBLEARN = True
except ImportError:  # pragma: no cover
    HAS_IMBLEARN = False

BACKEND = {"name": "lightgbm" if (HAS_LGBM and HAS_IMBLEARN) else "sklearn"}


def configure(backend="auto"):
    """Select the back-end; 'auto' = lightgbm when installed, else sklearn."""
    if backend == "auto":
        backend = "lightgbm" if (HAS_LGBM and HAS_IMBLEARN) else "sklearn"
    if backend == "lightgbm" and not (HAS_LGBM and HAS_IMBLEARN):
        raise SystemExit("--backend lightgbm needs:  pip install lightgbm imbalanced-learn")
    if backend not in ("lightgbm", "sklearn"):
        raise SystemExit(f"unknown backend {backend!r}")
    BACKEND["name"] = backend
    return backend


def gbdt_name():
    return "LightGBM" if BACKEND["name"] == "lightgbm" else "HistGB (LightGBM-style)"


def smote_name():
    return "imbalanced-learn" if BACKEND["name"] == "lightgbm" else "built-in (src/models.py)"

# Models of the original thesis + new ones added in the revision
ORIGINAL_MODELS = ["GaussianNB", "KNN", "RandomForest", "LightGBM"]
NEW_MODELS = ["DecisionTree", "LogisticRegression", "MLP"]
ALL_MODELS = ORIGINAL_MODELS + NEW_MODELS


def make_model(name, n_jobs=-1):
    if name == "GaussianNB":
        return GaussianNB()
    if name == "KNN":
        return KNeighborsClassifier(n_neighbors=5, n_jobs=n_jobs)
    if name == "RandomForest":
        return RandomForestClassifier(n_estimators=100, n_jobs=n_jobs, random_state=SEED)
    if name == "LightGBM":
        if BACKEND["name"] == "lightgbm":
            return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.1, num_leaves=63,
                                      subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                      random_state=SEED, n_jobs=n_jobs, verbose=-1)
        return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1,
                                              max_leaf_nodes=63, early_stopping=False,
                                              random_state=SEED)
    if name == "DecisionTree":
        return DecisionTreeClassifier(random_state=SEED)
    if name == "LogisticRegression":
        return LogisticRegression(max_iter=300)
    if name == "MLP":
        return MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=60, early_stopping=True,
                             random_state=SEED)
    if name == "SGD":
        return SGDClassifier(loss="log_loss", alpha=1e-4, random_state=SEED)
    raise ValueError(name)


def display_name(name):
    return gbdt_name() if name == "LightGBM" else name


# --------------------------------------------------------------------- SMOTE
def smote(X, y, ratio=0.5, k=5, seed=SEED):
    """Oversample every class with fewer than ratio * n_majority samples up to
    that size.  ratio=1.0 gives a fully balanced set (as in the thesis);
    the default 0.5 keeps training time reasonable on 600k flows."""
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y)
    classes, counts = np.unique(y, return_counts=True)
    target_n = int(ratio * counts.max())
    targets = {c: target_n for c, n in zip(classes, counts) if n < target_n and n > 1}
    if not targets:
        return X, y
    if BACKEND["name"] == "lightgbm":
        sm = _ImbSMOTE(sampling_strategy=targets, k_neighbors=min(k, min(counts[counts > 1]) - 1),
                       random_state=seed)
        return sm.fit_resample(X, y)
    rng = np.random.default_rng(seed)
    new_X, new_y = [X], [y]
    for c, tgt in targets.items():
        Xc = X[y == c]
        n_new = tgt - len(Xc)
        kk = min(k, len(Xc) - 1)
        nn = NearestNeighbors(n_neighbors=kk + 1).fit(Xc)
        base = rng.integers(0, len(Xc), n_new)
        neigh = nn.kneighbors(Xc[base], return_distance=False)[:, 1:]
        pick = neigh[np.arange(n_new), rng.integers(0, kk, n_new)]
        gap = rng.random((n_new, 1), dtype=np.float32)
        new_X.append(Xc[base] + gap * (Xc[pick] - Xc[base]))
        new_y.append(np.full(n_new, c, dtype=y.dtype))
    return np.vstack(new_X), np.concatenate(new_y)


def stratified_cap(X, y, cap, seed=SEED):
    """Stratified subsample of at most `cap` rows (used only to keep KNN tractable)."""
    if cap is None or len(y) <= cap:
        return X, y
    rng = np.random.default_rng(seed)
    idx = []
    classes, counts = np.unique(y, return_counts=True)
    for c, n in zip(classes, counts):
        take = max(1, int(round(cap * n / len(y))))
        idx.append(rng.choice(np.flatnonzero(y == c), min(take, n), replace=False))
    idx = np.concatenate(idx)
    return X[idx], y[idx]


def fit_leakage_free(name, X_train, y_train, use_smote=True, smote_ratio=0.5,
                     knn_cap=50000, n_jobs=-1):
    """Scale -> (SMOTE on TRAINING data only) -> fit.  Returns a fitted Pipeline.
    The scaler is learnt on the training data only, so no statistic of the test
    set reaches the model."""
    scaler = MinMaxScaler().fit(X_train)
    Xs = scaler.transform(X_train).astype(np.float32)
    y = np.asarray(y_train)
    if use_smote:
        Xs, y = smote(Xs, y, ratio=smote_ratio)
    if name == "KNN":
        Xs, y = stratified_cap(Xs, y, knn_cap)
    model = make_model(name, n_jobs=n_jobs)
    model.fit(Xs, y)
    return Pipeline([("scaler", scaler), ("model", model)])
