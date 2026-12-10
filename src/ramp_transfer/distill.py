"""Distill a TabICL transfer teacher into a small CatBoost student for fast plant-floor inference."""

import pickle
import time

import numpy as np
import pandas as pd

from ramp_transfer.models import _catboost, _pooled_frame, fit_predict


def _augment(x: np.ndarray, n_aug: int, rng: np.random.Generator) -> np.ndarray:
    # Mixup between random row pairs plus small jitter covers the region between known batches
    if len(x) < 2 or n_aug <= 0:
        return x[:0]
    sd = np.nanstd(x, axis=0)
    sd = np.where(np.isfinite(sd) & (sd > 0), sd, 0.0)
    i, j = rng.integers(0, len(x), n_aug), rng.integers(0, len(x), n_aug)
    lam = rng.uniform(0, 1, (n_aug, 1))
    return lam * x[i] + (1 - lam) * x[j] + rng.normal(0, 0.05, (n_aug, x.shape[1])) * sd


def distill(
    source: pd.DataFrame,
    train: pd.DataFrame,
    pool_x: pd.DataFrame,
    test: pd.DataFrame,
    features: list[str],
    n_aug: int = 1000,
    seed: int = 0,
) -> dict:
    """Teacher pseudo-labels the unlabeled target pool + augmented points; student never sees test rows."""
    rng = np.random.default_rng(seed)
    pids = sorted(set(source["process"]) | set(train["process"]) | set(test["process"]))
    tgt_pid = test["process"].iloc[0]
    x_tgt = pd.concat([train[features], pool_x[features]]).to_numpy(float)
    aug = pd.DataFrame(_augment(x_tgt, n_aug, rng), columns=features)
    aug["process"] = tgt_pid
    query = pd.concat([pool_x[features + ["process"]], aug], ignore_index=True).assign(y=np.nan)

    t0 = time.perf_counter()
    mu_teacher = fit_predict("tabicl_transfer", source, train, test, features)[0]
    teacher_ms_per_1k = (time.perf_counter() - t0) / max(len(test), 1) * 1e6
    y_pseudo = fit_predict("tabicl_transfer", source, train, query, features)[0]

    # Student sees real labels (source, target batches upweighted) plus teacher pseudo-labels
    fit_df = pd.concat([source, train, query.assign(y=y_pseudo)], ignore_index=True)
    w = np.ones(len(fit_df))
    w[len(source) : len(source) + len(train)] = 10.0
    student = _catboost().fit(_pooled_frame(fit_df, features, pids), fit_df["y"].to_numpy(float), sample_weight=w)
    t1 = time.perf_counter()
    mu_student = student.predict(_pooled_frame(test, features, pids))
    student_ms_per_1k = (time.perf_counter() - t1) / max(len(test), 1) * 1e6

    return {
        "mu_teacher": mu_teacher,
        "mu_student": mu_student,
        "teacher_ms_per_1k": teacher_ms_per_1k,
        "student_ms_per_1k": student_ms_per_1k,
        "student_kb": len(pickle.dumps(student)) / 1024,
    }
