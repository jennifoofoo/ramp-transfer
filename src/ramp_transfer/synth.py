"""Synthetic family of related process steps with an exact similarity knob.

Sources form a family around f_shared. The target mixes f_shared (weight rho) with an own
function that is orthogonalized against f_shared and every source function, so rho = 0 means
the neighbors carry no linear information about the target and rho < 0 means misleading neighbors.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

SHARED = ["temp", "time", "solids", "particle", "pressure", "humidity"]
OWN = ["own0", "own1"]
FEATURES = SHARED + OWN
SOURCE_RHO = 0.9  # how strongly the sources share f_shared


@dataclass
class Family:
    source: pd.DataFrame
    target: pd.DataFrame
    rho: float


@dataclass
class MultiSourceFamily:
    source: pd.DataFrame
    target: pd.DataFrame
    source_rhos: dict[int, float]
    meta_coupled: bool


class _RandomFn:
    """Smooth process response: main effects plus mild curvature and interactions."""

    def __init__(self, rng: np.random.Generator, n_terms: int = 6, curvature: float = 0.6):
        d = len(SHARED)
        self.lin = rng.normal(0, 1, size=d)
        self.u = rng.normal(0, 0.5, size=(n_terms, d))
        self.c = rng.uniform(0, 2 * np.pi, size=n_terms)
        self.w = rng.normal(0, curvature, size=n_terms)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return x @ self.lin + np.sin(x @ self.u.T + self.c) @ self.w


class _Mix:
    """a * f + b * g, standardized on a reference sample."""

    def __init__(self, parts, ref):
        self.parts = parts
        raw = self._raw(ref)
        self.mu, self.sd = raw.mean(), raw.std()

    def _raw(self, x):
        return sum(w * f(x) for w, f in self.parts)

    def __call__(self, x):
        return (self._raw(x) - self.mu) / self.sd


class _Orthogonal:
    """g minus its least-squares projection onto `basis` (plus a constant), on the reference sample."""

    def __init__(self, g, basis, ref):
        self.g, self.basis = g, basis
        b = self._design(ref)
        self.coef = np.linalg.lstsq(b, g(ref), rcond=None)[0]
        resid = g(ref) - b @ self.coef
        self.sd = resid.std()

    def _design(self, x):
        return np.column_stack([f(x) for f in self.basis] + [np.ones(len(x))])

    def __call__(self, x):
        return (self.g(x) - self._design(x) @ self.coef) / self.sd


def _frame(rng, signal, n, pid, noise):
    shift = rng.normal(0, 0.3, size=len(SHARED))
    x = rng.normal(shift, 1.0, size=(n, len(SHARED)))
    own = rng.normal(0, 1, size=(n, len(OWN)))
    beta = rng.normal(0, 0.3, size=len(OWN))
    scale, offset = rng.uniform(0.7, 1.3), rng.normal(0, 0.5)
    y_clean = scale * signal(x)
    df = pd.DataFrame(np.hstack([x, own]), columns=FEATURES)
    df["process"] = pid
    df["y_clean"] = y_clean  # used only in tests
    df["y"] = y_clean + offset + own @ beta + rng.normal(0, noise, size=n)
    return df


def make_family(
    rho: float,
    n_sources: int = 3,
    n_per_source: int = 200,
    n_target: int = 120,
    noise: float = 0.15,
    seed: int = 0,
) -> Family:
    if not -1 <= rho <= 1:
        raise ValueError("rho must be in [-1, 1]")
    rng = np.random.default_rng(seed)
    ref = rng.normal(0, 1, size=(4000, len(SHARED)))
    f_shared = _Mix([(1.0, _RandomFn(rng))], ref)
    s = np.sqrt(1 - SOURCE_RHO**2)
    src_fns = [_Mix([(SOURCE_RHO, f_shared), (s, _Mix([(1.0, _RandomFn(rng))], ref))], ref) for _ in range(n_sources)]
    g_t = _Orthogonal(_RandomFn(rng), [f_shared, *src_fns], ref)
    tgt_fn = _Mix([(rho, f_shared), (np.sqrt(1 - rho**2), g_t)], ref)

    sources = [_frame(rng, fn, n_per_source, k, noise) for k, fn in enumerate(src_fns)]
    target = _frame(rng, tgt_fn, n_target, n_sources, noise)
    return Family(pd.concat(sources, ignore_index=True), target, rho)


def _frame_with_shift(rng, signal, n, pid, noise, shift, scale_sd=0.08, offset_sd=0.15):
    x = rng.normal(shift, 1.0, size=(n, len(SHARED)))
    own = rng.normal(0, 1, size=(n, len(OWN)))
    beta = rng.normal(0, 0.25, size=len(OWN))
    scale = 1.0 + rng.normal(0, scale_sd)
    offset = rng.normal(0, offset_sd)
    y_clean = scale * signal(x)
    df = pd.DataFrame(np.hstack([x, own]), columns=FEATURES)
    df["process"] = pid
    df["group"] = f"src_{pid}"
    df["y_clean"] = y_clean
    df["y"] = y_clean + offset + own @ beta + rng.normal(0, noise, size=n)
    return df


def make_multi_source(
    source_rhos: list[float],
    n_per_source: int = 80,
    n_target: int = 120,
    noise: float = 0.15,
    meta_coupled: bool = True,
    seed: int = 0,
) -> MultiSourceFamily:
    """One target plus K sources with known functional similarities `source_rhos`."""
    rng = np.random.default_rng(seed)
    ref = rng.normal(0, 1, size=(4000, len(SHARED)))
    f_tgt = _Mix([(1.0, _RandomFn(rng))], ref)
    tgt_shift = rng.normal(0, 1.0, size=len(SHARED))
    tgt_shift = tgt_shift / (np.linalg.norm(tgt_shift) + 1e-8) * 1.5

    sources, rho_map = [], {}
    for k, rho in enumerate(source_rhos):
        g_k = _Orthogonal(_RandomFn(rng), [f_tgt], ref)
        fn_k = _Mix([(rho, f_tgt), (np.sqrt(max(0.0, 1 - rho**2)), g_k)], ref)
        if meta_coupled:
            eps = rng.normal(0, 1.0, size=len(SHARED))
            eps = eps - (eps @ tgt_shift) / (tgt_shift @ tgt_shift + 1e-8) * tgt_shift
            eps = eps / (np.linalg.norm(eps) + 1e-8) * 1.5
            shift_k = rho * tgt_shift + np.sqrt(max(0.0, 1 - rho**2)) * eps
        else:
            shift_k = rng.normal(0, 1.0, size=len(SHARED))
        sources.append(_frame_with_shift(rng, fn_k, n_per_source, k, noise, shift_k))
        rho_map[k] = float(rho)

    target = _frame_with_shift(rng, f_tgt, n_target, len(source_rhos), noise, tgt_shift)
    target["group"] = "target"
    return MultiSourceFamily(pd.concat(sources, ignore_index=True), target, rho_map, meta_coupled)
