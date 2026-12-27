"""All methods behind one interface: fit on (source, target-train), predict target-test."""

import warnings
from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)

METHODS = [
    "gbm_target",
    "gp_target",
    "tabicl_target",
    "tabicl_transfer",
    "gbm_pooled",
    "delta_gp",
    "gp_pooled",
    "tabicl_gated",
    "catboost_target",
    "catboost_pooled",
    "catboost_weighted",
]
EXTRA_METHODS = ["tabpfn_transfer"]  # needs a TabPFN licence token, run locally
BASELINES = ["source_mean", "target_mean", "shrunk_mean"]  # ignore all features
LABELS = {
    "gbm_target": "A: gradient boosting, target only",
    "gp_target": "B: GP, target only",
    "tabicl_target": "C: TabICL, target only",
    "tabicl_transfer": "D: TabICL + neighbours in context",
    "gbm_pooled": "E: gradient boosting, pooled",
    "delta_gp": "F: correction model (source + GP on residuals)",
    "gp_pooled": "G: GP, pooled (multi-task)",
    "tabicl_gated": "H: TabICL, gated",
    "catboost_target": "I: CatBoost, target only",
    "catboost_pooled": "J: CatBoost, pooled",
    "catboost_weighted": "L: CatBoost, pooled (target upweighted)",
    "tabpfn_transfer": "K: TabPFN + neighbours in context",
}
NO_CONFORMAL = {"tabicl_gated"}  # too expensive to wrap in CV+
ALPHA = 0.2  # 80 % intervals

# Returns (mean, lower, upper); lower/upper are NaN if the method has no native interval.
Prediction = tuple[np.ndarray, np.ndarray, np.ndarray]
FitPredict = Callable[[pd.DataFrame, pd.DataFrame, list[str]], Prediction]

_tabicl_cache: dict = {}


def _nan(n: int) -> np.ndarray:
    return np.full(n, np.nan)


def _mean_only(train: pd.DataFrame, n_test: int) -> Prediction:
    return np.full(n_test, train["y"].mean()), _nan(n_test), _nan(n_test)


def _baseline(method: str, source: pd.DataFrame, train: pd.DataFrame) -> float:
    groups = source.groupby("process")["y"]
    prior, n = groups.mean().mean(), len(train)
    if method == "source_mean" or (n == 0 and method == "shrunk_mean"):
        return prior
    if method == "target_mean":
        return train["y"].mean()
    # weight from the source products only: spread between products vs noise within one
    between = groups.mean().var()
    within = groups.var().mean()
    w = n * between / (n * between + within)
    return w * train["y"].mean() + (1 - w) * prior


def _pooled_frame(df: pd.DataFrame, features: list[str], process_ids: list[int]) -> np.ndarray:
    onehot = np.stack([(df["process"] == p).to_numpy(float) for p in process_ids], axis=1)
    return np.hstack([df[features].to_numpy(float), onehot])


def _gp(x_tr, y_tr, x_te, restarts: int = 1, n_scale: int | None = None) -> Prediction:
    imp = SimpleImputer(strategy="median", keep_empty_features=True).fit(x_tr)
    x_tr, x_te = imp.transform(x_tr), imp.transform(x_te)
    k = x_tr.shape[1] if n_scale is None else n_scale
    sc = StandardScaler().fit(x_tr[:, :k])
    tr_s = np.hstack([sc.transform(x_tr[:, :k]), x_tr[:, k:]])
    te_s = np.hstack([sc.transform(x_te[:, :k]), x_te[:, k:]])
    n_restarts = 0 if len(x_tr) > 250 else restarts
    kernel = ConstantKernel() * RBF(np.ones(tr_s.shape[1])) + WhiteKernel(0.1)
    gp = GaussianProcessRegressor(kernel, normalize_y=True, n_restarts_optimizer=n_restarts, random_state=0)
    gp.fit(tr_s, y_tr)
    mu, sd = gp.predict(te_s, return_std=True)
    z = 1.2816  # 80 % normal interval
    return mu, mu - z * sd, mu + z * sd


def _gated_choice(source, train, features) -> str:
    """Pick target-only or transfer TabICL by K-fold error on the target batches.

    Below 3 batches there is nothing to validate on, so transfer is used; ties go to target-only.
    """
    n = len(train)
    if n < 3:
        return "tabicl_transfer"
    folds = np.arange(n) % min(n, 5)
    err = {"tabicl_target": 0.0, "tabicl_transfer": 0.0}
    for f in np.unique(folds):
        fit_part, held = train[folds != f], train[folds == f]
        for m in err:
            mu = fit_predict(m, source, fit_part, held, features)[0]
            err[m] += float(np.sum((mu - held["y"].to_numpy()) ** 2))
    return min(err, key=err.get)


def _catboost():
    from catboost import CatBoostRegressor

    return CatBoostRegressor(iterations=500, learning_rate=0.05, depth=6, verbose=0, random_seed=0, thread_count=2)


def _tabpfn_fit_predict(x_ctx, y_ctx, x_test) -> Prediction:
    from tabpfn import TabPFNRegressor

    if "tabpfn" not in _tabicl_cache:
        _tabicl_cache["tabpfn"] = TabPFNRegressor(n_estimators=4, random_state=0)
    m = _tabicl_cache["tabpfn"].fit(x_ctx, y_ctx)
    out = m.predict(x_test, output_type="quantiles", quantiles=[ALPHA / 2, 0.5, 1 - ALPHA / 2])
    mu = m.predict(x_test)
    return np.asarray(mu), np.asarray(out[0]), np.asarray(out[2])


def _tabicl():
    from tabicl import TabICLRegressor

    if "model" not in _tabicl_cache:
        _tabicl_cache["model"] = TabICLRegressor(n_estimators=4, random_state=0)
    return _tabicl_cache["model"]


def _tabicl_fit_predict(x_ctx, y_ctx, x_test) -> Prediction:
    model = _tabicl()
    model.fit(x_ctx, y_ctx)
    out = model.predict(x_test, output_type=["mean", "quantiles"], alphas=[ALPHA / 2, 1 - ALPHA / 2])
    q = np.asarray(out["quantiles"])
    return np.asarray(out["mean"]), q[:, 0], q[:, 1]


def fit_predict(
    method: str,
    source: pd.DataFrame,
    train: pd.DataFrame,
    test: pd.DataFrame,
    features: list[str],
) -> Prediction:
    n, n_test = len(train), len(test)
    x_tr, y_tr = train[features].to_numpy(float), train["y"].to_numpy(float)
    x_te = test[features].to_numpy(float)

    if method in BASELINES:
        return np.full(n_test, _baseline(method, source, train)), _nan(n_test), _nan(n_test)

    if method == "gbm_target":
        if n < 5:
            return _mean_only(train, n_test)
        m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, min_samples_leaf=2, random_state=0)
        return m.fit(x_tr, y_tr).predict(x_te), _nan(n_test), _nan(n_test)

    if method == "gp_target":
        if n < 2:
            return _mean_only(train, n_test)
        return _gp(x_tr, y_tr, x_te)

    if method == "tabicl_target":
        if n < 2:
            return _mean_only(train, n_test)
        return _tabicl_fit_predict(x_tr, y_tr, x_te)

    if method == "delta_gp":
        x_src, y_src = source[features].to_numpy(float), source["y"].to_numpy(float)
        base = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, min_samples_leaf=5, random_state=0)
        base.fit(x_src, y_src)
        b_te = base.predict(x_te)
        if n == 0:
            return b_te, _nan(n_test), _nan(n_test)
        resid = y_tr - base.predict(x_tr)
        if n < 2:
            return b_te + resid.mean(), _nan(n_test), _nan(n_test)
        mu, lo, hi = _gp(x_tr, resid, x_te)
        return b_te + mu, b_te + lo, b_te + hi

    if method == "tabicl_gated":
        return fit_predict(_gated_choice(source, train, features), source, train, test, features)

    if method == "catboost_target":
        if n < 5:
            return _mean_only(train, n_test)
        m = _catboost().fit(x_tr, y_tr)
        return m.predict(x_te), _nan(n_test), _nan(n_test)

    # the target's process id is metadata, known even before its first batch
    pids = sorted(set(source["process"]) | set(train["process"]) | set(test["process"]))
    ctx = pd.concat([source, train], ignore_index=True)
    if len(ctx) == 0:
        return _nan(n_test), _nan(n_test), _nan(n_test)
    if len(ctx) < 2:
        return _mean_only(ctx, n_test)
    x_ctx, y_ctx = _pooled_frame(ctx, features, pids), ctx["y"].to_numpy(float)
    x_te_p = _pooled_frame(test, features, pids)

    if method == "tabicl_transfer":
        return _tabicl_fit_predict(x_ctx, y_ctx, x_te_p)

    if method == "gbm_pooled":
        m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, min_samples_leaf=5, random_state=0)
        return m.fit(x_ctx, y_ctx).predict(x_te_p), _nan(n_test), _nan(n_test)

    if method == "gp_pooled":
        return _gp(x_ctx, y_ctx, x_te_p, n_scale=len(features))

    if method == "catboost_pooled":
        return _catboost().fit(x_ctx, y_ctx).predict(x_te_p), _nan(n_test), _nan(n_test)

    if method == "catboost_weighted":
        # Upweight target batches so n=1..5 rows are not drowned out by hundreds of source rows
        w = np.ones(len(ctx), dtype=float)
        if n > 0 and len(source) > 0:
            w[len(source) :] = min(50.0, max(1.0, len(source) / n))
        return _catboost().fit(x_ctx, y_ctx, sample_weight=w).predict(x_te_p), _nan(n_test), _nan(n_test)

    if method == "tabpfn_transfer":
        return _tabpfn_fit_predict(x_ctx, y_ctx, x_te_p)

    raise ValueError(f"unknown method {method}")


def _tabicl_cls():
    from tabicl import TabICLClassifier

    if "cls" not in _tabicl_cache:
        _tabicl_cache["cls"] = TabICLClassifier(n_estimators=4, random_state=0)
    return _tabicl_cache["cls"]


def fit_predict_proba(method: str, x_ctx: np.ndarray, y_ctx: np.ndarray, x_test: np.ndarray) -> np.ndarray:
    """P(y=1) for binary targets; falls back to the context base rate if a class is missing."""
    y_ctx = np.asarray(y_ctx, int)
    if len(y_ctx) == 0:
        return np.full(len(x_test), 0.5)
    if len(np.unique(y_ctx)) < 2:
        return np.full(len(x_test), float(y_ctx.mean()))
    if method.startswith("tabicl"):
        return _tabicl_cls().fit(x_ctx, y_ctx).predict_proba(x_test)[:, 1]
    if method.startswith("catboost"):
        from catboost import CatBoostClassifier

        m = CatBoostClassifier(iterations=300, learning_rate=0.05, depth=6, verbose=0, random_seed=0, thread_count=4)
        return m.fit(x_ctx, y_ctx).predict_proba(x_test)[:, 1]
    raise ValueError(method)


def fit_predict_quantiles(method: str, x_ctx, y_ctx, x_test, q: tuple[float, ...] = (0.1, 0.5, 0.9)) -> np.ndarray:
    """Quantile predictions, shape (n_test, len(q))."""
    if method.startswith("tabicl"):
        return np.asarray(_tabicl().fit(x_ctx, y_ctx).predict(x_test, output_type="quantiles", alphas=list(q)))
    if method.startswith("catboost"):
        from catboost import CatBoostRegressor

        loss = "MultiQuantile:alpha=" + ",".join(str(a) for a in q)
        m = CatBoostRegressor(iterations=300, learning_rate=0.05, depth=6, loss_function=loss, verbose=0,
                              random_seed=0, thread_count=4)
        return np.asarray(m.fit(x_ctx, y_ctx).predict(x_test))
    raise ValueError(method)
