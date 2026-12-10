"""LLM agent tasks around the TFM pipeline: schema mapping (A1), fault triage (A2), feature hypotheses (A3).

Agents only see source data and unlabeled target features; target labels never enter a prompt.
"""

import ast
import difflib
import json
import re
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from ramp_transfer.models import _catboost

# prompts -> completions (batched so a vLLM engine can serve many tasks at once)
LLM = Callable[[list[str]], list[str]]

DESCRIPTIONS = {
    "steel": {
        "target": "tensile strength of the steel after heat treatment (MPa)",
        "C": ("carbon content", "wt%"),
        "Mn": ("manganese content", "wt%"),
        "Cr": ("chromium content", "wt%"),
        "Mo": ("molybdenum content", "wt%"),
        "Ni": ("nickel content", "wt%"),
        "Si": ("silicon content", "wt%"),
        "V": ("vanadium content", "wt%"),
        "Cu": ("copper content", "wt%"),
        "Al": ("aluminium content", "wt%"),
        "austenitize_T": ("austenitizing / hardening temperature", "degC"),
        "temper_T": ("tempering temperature", "degC"),
    },
    "pharma": {
        "target": "average dissolution of the tablet batch (% released)",
        "strength_mg": ("API dose per tablet", "mg"),
        "size": ("batch size", "tablets"),
        "api_water": ("water content of the API lot", "%"),
        "api_total_impurities": ("total impurities of the API lot", "%"),
        "api_content": ("assay of the API lot", "%"),
        "api_ps05": ("API particle size d50", "um"),
        "lactose_water": ("water content of lactose excipient", "%"),
        "smcc_water": ("water content of silicified MCC", "%"),
        "smcc_bd": ("bulk density of silicified MCC", "g/ml"),
        "starch_water": ("water content of starch", "%"),
        "tbl_speed_mean": ("tablet press speed", "rpm"),
        "main_CompForce mean": ("main compression force, mean", "kN"),
        "main_CompForce_sd": ("main compression force, std dev", "kN"),
        "pre_CompForce_mean": ("pre-compression force, mean", "kN"),
        "tbl_fill_mean": ("die fill depth", "mm"),
        "stiffness_mean": ("tablet press stiffness signal", "a.u."),
        "ejection_mean": ("ejection force", "N"),
        "tbl_av_hardness": ("in-process tablet hardness", "N"),
        "tbl_rsd_weight": ("relative std dev of tablet weight", "%"),
        "tbl_tensile": ("in-process tablet tensile strength", "MPa"),
        "tbl_yield": ("tableting yield", "%"),
    },
}

ALIASES = {
    "C": ["carbon_wt", "Kohlenstoff", "c_content", "C_ppm_lab"],
    "Mn": ["manganese", "Mn_gew", "mn_level"],
    "Cr": ["chromium", "Chrom_anteil", "cr_level"],
    "Mo": ["molybdenum", "Molybdaen", "mo_level"],
    "Ni": ["nickel", "Ni_gehalt", "ni_level"],
    "Si": ["silicon", "Silizium", "si_level"],
    "V": ["vanadium", "Vanadium_spur", "v_trace"],
    "Cu": ["copper", "Kupfer", "cu_trace"],
    "Al": ["aluminium", "Al_spur", "al_trace"],
    "austenitize_T": ["T_harden", "Haertetemp", "aust_temp"],
    "temper_T": ["T_temper", "Anlasstemp", "tempering"],
    "strength_mg": ["dose", "Wirkstoffmenge", "api_dose"],
    "size": ["lot_size", "Chargengroesse", "n_tablets"],
    "api_water": ["api_moisture", "Wirkstoff_feuchte", "kf_api"],
    "api_total_impurities": ["api_imp_total", "Verunreinigung_API", "api_impurity"],
    "api_content": ["api_assay", "Gehalt_API", "assay_lot"],
    "api_ps05": ["api_d50", "Partikel_d50", "psd_x50"],
    "lactose_water": ["lactose_moisture", "Laktose_feuchte", "kf_lactose"],
    "smcc_water": ["mcc_moisture", "SMCC_feuchte", "kf_mcc"],
    "smcc_bd": ["mcc_bulk_density", "SMCC_schuettdichte", "bd_mcc"],
    "starch_water": ["starch_moisture", "Staerke_feuchte", "kf_starch"],
    "tbl_speed_mean": ["press_speed", "Pressengeschw", "turret_rpm"],
    "main_CompForce mean": ["main_force", "Hauptpresskraft", "mc_force_avg"],
    "main_CompForce_sd": ["main_force_std", "Hauptpresskraft_sd", "mc_force_sd"],
    "pre_CompForce_mean": ["pre_force", "Vorpresskraft", "pc_force_avg"],
    "tbl_fill_mean": ["fill_depth", "Fuelltiefe", "die_fill"],
    "stiffness_mean": ["press_stiffness", "Steifigkeit", "stiff_sig"],
    "ejection_mean": ["eject_force", "Ausstosskraft", "ejection"],
    "tbl_av_hardness": ["ipc_hardness", "Bruchfestigkeit", "hardness_avg"],
    "tbl_rsd_weight": ["weight_rsd", "Gewicht_rsd", "mass_cv"],
    "tbl_tensile": ["ipc_tensile", "Zugfestigkeit_tbl", "tensile_ipc"],
    "tbl_yield": ["yield_pct", "Ausbeute", "process_yield"],
}

# forward conversion applied by the "foreign plant export", and its inverse the agent must name
CONVERSIONS = {
    "C_to_F": (lambda x: x * 1.8 + 32, "F_to_C"),
    "pct_to_ppm": (lambda x: x * 1e4, "ppm_to_pct"),
    "kN_to_N": (lambda x: x * 1e3, "N_to_kN"),
    "mg_to_g": (lambda x: x / 1e3, "g_to_mg"),
    "pct_to_frac": (lambda x: x / 100, "frac_to_pct"),
}
INVERSE = {
    "none": lambda x: x,
    "F_to_C": lambda x: (x - 32) / 1.8,
    "ppm_to_pct": lambda x: x / 1e4,
    "N_to_kN": lambda x: x / 1e3,
    "g_to_mg": lambda x: x * 1e3,
    "frac_to_pct": lambda x: x * 100,
}
CONVERTIBLE = {
    "austenitize_T": "C_to_F",
    "temper_T": "C_to_F",
    "V": "pct_to_ppm",
    "Al": "pct_to_ppm",
    "Cu": "pct_to_ppm",
    "main_CompForce mean": "kN_to_N",
    "main_CompForce_sd": "kN_to_N",
    "pre_CompForce_mean": "kN_to_N",
    "strength_mg": "mg_to_g",
    "api_water": "pct_to_frac",
    "starch_water": "pct_to_frac",
    "tbl_yield": "pct_to_frac",
}


def parse_json(text: str) -> dict | list | None:
    """Take the last parseable JSON object/array in an LLM answer (reasoning models add prose first)."""
    text = re.sub(r"```(?:json)?", "", text)
    best, best_end, skip_to = None, -1, -1
    for m in re.finditer(r"[\{\[]", text):
        if m.start() < skip_to:  # inside an already parsed outer object
            continue
        try:
            obj, end = json.JSONDecoder().raw_decode(text, m.start())
        except json.JSONDecodeError:
            continue
        skip_to = end
        if end > best_end:
            best, best_end = obj, end
    return best


def _stats(x: pd.Series) -> str:
    v = pd.to_numeric(x, errors="coerce").dropna()
    if v.empty:
        return "all missing"
    return f"min={v.min():.4g}, median={v.median():.4g}, max={v.max():.4g}"


# ---------- A1: schema onboarding ----------


def scramble_schema(target_x: pd.DataFrame, features: list[str], seed: int) -> tuple[pd.DataFrame, dict]:
    """Rename, reorder and unit-convert a target plant export. Returns frame + ground truth {alias: (feat, inv)}."""
    rng = np.random.default_rng(seed)
    out, truth = {}, {}
    for f in features:
        alias = ALIASES[f][rng.integers(len(ALIASES[f]))]
        col = pd.to_numeric(target_x[f], errors="coerce").to_numpy(float)
        inv = "none"
        if f in CONVERTIBLE and rng.random() < 0.6:
            fwd, inv = CONVERSIONS[CONVERTIBLE[f]]
            col = fwd(col)
        out[alias] = col
        truth[alias] = (f, inv)
    order = rng.permutation(list(out))
    return pd.DataFrame({a: out[a] for a in order}, index=target_x.index), truth


def schema_prompt(dataset: str, source: pd.DataFrame, foreign: pd.DataFrame, features: list[str]) -> str:
    desc = DESCRIPTIONS[dataset]
    canon = "\n".join(f"- {f}: {desc[f][0]} [{desc[f][1]}]; history: {_stats(source[f])}" for f in features)
    alien = "\n".join(f"- {a}: {_stats(foreign[a])}" for a in foreign.columns)
    return (
        "You onboard a new production line into a shared quality-prediction schema.\n"
        f"Canonical schema (unit; value ranges in our historical data):\n{canon}\n\n"
        f"Columns exported by the new line (value ranges):\n{alien}\n\n"
        "Map every exported column to exactly one canonical feature and pick the conversion that brings it "
        f"to the canonical unit, one of {sorted(INVERSE)}.\n"
        'Answer only JSON: {"<exported column>": {"feature": "<canonical>", "conversion": "<name>"}, ...}'
    )


def naive_mapping(foreign: pd.DataFrame, features: list[str]) -> dict:
    """String-similarity baseline without unit reasoning."""
    out = {}
    for a in foreign.columns:
        best = difflib.get_close_matches(a.lower(), [f.lower() for f in features], n=1, cutoff=0.0)
        f = next(f for f in features if f.lower() == best[0]) if best else features[0]
        out[a] = {"feature": f, "conversion": "none"}
    return out


def apply_mapping(foreign: pd.DataFrame, mapping: dict, features: list[str]) -> pd.DataFrame:
    out = pd.DataFrame(np.nan, index=foreign.index, columns=features)
    for a, spec in (mapping or {}).items():
        if not isinstance(spec, dict) or a not in foreign.columns:
            continue
        f, conv = spec.get("feature"), spec.get("conversion", "none")
        if f in features and out[f].isna().all():
            out[f] = INVERSE.get(conv, INVERSE["none"])(foreign[a].to_numpy(float))
    return out


def mapping_accuracy(mapping: dict, truth: dict) -> tuple[float, float]:
    feat_ok, full_ok = [], []
    for a, (f, inv) in truth.items():
        spec = (mapping or {}).get(a) or {}
        ok_f = isinstance(spec, dict) and spec.get("feature") == f
        feat_ok.append(ok_f)
        full_ok.append(ok_f and spec.get("conversion", "none") == inv)
    return float(np.mean(feat_ok)), float(np.mean(full_ok))


# ---------- A2: fault triage ----------

FAULTS = ["unit_feature", "y_offset", "y_unit", "drift"]


def inject_faults(source: pd.DataFrame, dataset: str, n_faulty: int, seed: int) -> tuple[pd.DataFrame, dict]:
    """Corrupt n_faulty source groups with realistic data errors. Returns frame + {group: fault}."""
    rng = np.random.default_rng(seed)
    src = source.copy()
    groups = sorted(src["process"].unique())
    bad = rng.choice(groups, min(n_faulty, len(groups)), replace=False)
    y_sd = float(src["y"].std()) or 1.0
    truth = {}
    for g in bad:
        fault = FAULTS[rng.integers(len(FAULTS))]
        m = src["process"] == g
        if fault == "unit_feature":
            col = "temper_T" if dataset == "steel" else "main_CompForce mean"
            src.loc[m, col] = src.loc[m, col] * (1.8 if dataset == "steel" else 1e3) + (32 if dataset == "steel" else 0)
        elif fault == "y_offset":
            src.loc[m, "y"] = src.loc[m, "y"] + 2.5 * y_sd
        elif fault == "y_unit":
            src.loc[m, "y"] = src.loc[m, "y"] * (0.145 if dataset == "steel" else 0.01)  # MPa->ksi, %->fraction
        else:
            src.loc[m, "y"] = src.loc[m, "y"] + np.linspace(0, 3 * y_sd, int(m.sum()))
        truth[int(g)] = fault
    return src, truth


def diagnostics(source: pd.DataFrame, target_x: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Per-source-group evidence from source labels and unlabeled target features only."""
    from ramp_transfer.neighbors import rank_neighbors

    mmd = dict(rank_neighbors(source, target_x, features, metric="mmd"))
    x = source[features].apply(pd.to_numeric, errors="coerce")
    med, mad = x.median(), (x - x.median()).abs().median().replace(0, np.nan)
    pids = sorted(source["process"].unique())
    resid = pd.Series(np.nan, index=source.index)
    for g in pids:
        m = source["process"] == g
        rest = source[~m]
        if rest["process"].nunique() < 1 or len(rest) < 5:
            continue
        model = _catboost().set_params(iterations=200).fit(rest[features].to_numpy(float), rest["y"].to_numpy(float))
        resid[m] = source.loc[m, "y"].to_numpy(float) - model.predict(source.loc[m, features].to_numpy(float))
    r_sd = float(np.nanstd(resid)) or 1.0
    rows = []
    for g in pids:
        m = source["process"] == g
        z = ((x[m].median() - med) / (1.4826 * mad)).abs().dropna()
        r = resid[m].to_numpy(float)
        trend = spearmanr(np.arange(m.sum()), r).statistic if m.sum() > 4 and np.isfinite(r).all() else 0.0
        rows.append(
            {
                "group": int(g),
                "family": str(source.loc[m, "family"].iloc[0]) if "family" in source else str(g),
                "rows": int(m.sum()),
                "mmd_to_target": round(float(mmd.get(g, np.nan)), 3),
                "max_feature_z": round(float(z.max()) if len(z) else 0.0, 2),
                "max_z_feature": str(z.idxmax()) if len(z) else "",
                "y_median": round(float(source.loc[m, "y"].median()), 3),
                "logo_bias_z": round(float(np.nanmean(r)) / r_sd, 2),
                "logo_rmse_z": round(float(np.sqrt(np.nanmean(r**2))) / r_sd, 2),
                "resid_trend": round(float(trend if np.isfinite(trend) else 0.0), 2),
            }
        )
    return pd.DataFrame(rows)


def triage_prompt(dataset: str, diag: pd.DataFrame) -> str:
    return (
        "You curate historical source data for transfer learning. "
        f"Target quantity: {DESCRIPTIONS[dataset]['target']}.\n"
        "Each row is one historical product group. Some groups may contain data errors (wrong units in a feature "
        "or the target, offsets from a miscalibrated lab, drifting measurements). Genuinely different products are "
        "NOT errors and are valuable context.\n"
        "Columns: mmd_to_target = feature distance to the new product; max_feature_z = robust z of the most unusual "
        "feature median; logo_bias_z / logo_rmse_z = mean / RMS error when the group is predicted from all other "
        "groups (in residual-sd units); resid_trend = Spearman correlation of that error with row order.\n\n"
        f"{diag.to_string(index=False)}\n\n"
        'Which groups should be dropped as data errors? Answer only JSON: {"drop": [<group ids>], "reason": "<short>"}'
    )


def rule_triage(diag: pd.DataFrame) -> list[int]:
    """Fixed-threshold baseline on the same evidence the agent sees."""
    bad = (diag["logo_bias_z"].abs() > 2.0) | (diag["max_feature_z"] > 8.0) | (diag["resid_trend"].abs() > 0.7)
    return diag.loc[bad, "group"].astype(int).tolist()


def triage_scores(drop: list[int], truth: dict) -> dict:
    d, t = set(int(g) for g in drop), set(truth)
    tp = len(d & t)
    prec = tp / len(d) if d else 1.0
    rec = tp / len(t) if t else 1.0
    return {"precision": prec, "recall": rec, "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0}


# ---------- A3: feature hypotheses ----------

_SAFE_FUNCS = {"log": np.log, "log1p": np.log1p, "sqrt": np.sqrt, "exp": np.exp, "abs": np.abs}
_SAFE_FUNCS |= {"minimum": np.minimum, "maximum": np.maximum}


def safe_name(f: str) -> str:
    return re.sub(r"\W", "_", f)


def eval_expr(expr: str, df: pd.DataFrame, features: list[str]) -> np.ndarray:
    """Evaluate an arithmetic feature formula; only feature names, numbers, + - * / ** and a few numpy funcs."""
    env = {safe_name(f): pd.to_numeric(df[f], errors="coerce").to_numpy(float) for f in features}
    tree = ast.parse(expr, mode="eval")
    ok = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant, ast.Name, ast.Load, ast.Call)
    ok += (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.USub, ast.UAdd)
    for node in ast.walk(tree):
        if not isinstance(node, ok):
            raise ValueError(f"disallowed syntax {type(node).__name__}")
        if isinstance(node, ast.Name) and node.id not in env and node.id not in _SAFE_FUNCS:
            raise ValueError(f"unknown name {node.id}")
        if isinstance(node, ast.Call) and not (isinstance(node.func, ast.Name) and node.func.id in _SAFE_FUNCS):
            raise ValueError("disallowed call")
    with np.errstate(all="ignore"):
        out = eval(compile(tree, "<feature>", "eval"), {"__builtins__": {}}, env | _SAFE_FUNCS)  # noqa: S307
    out = np.broadcast_to(np.asarray(out, float), (len(df),)).copy()
    out[~np.isfinite(out)] = np.nan
    return out


def feature_prompt(dataset: str, source: pd.DataFrame, features: list[str], feedback: str = "") -> str:
    desc = DESCRIPTIONS[dataset]
    cols = "\n".join(f"- {safe_name(f)}: {desc[f][0]} [{desc[f][1]}]; {_stats(source[f])}" for f in features)
    fb = (
        f"\nCross-validated results of your previous proposals (lower RMSE is better):\n{feedback}\n"
        if feedback
        else ""
    )
    return (
        f"Target: {DESCRIPTIONS[dataset]['target']}. We predict it for a NEW product from very few batches, "
        "using related historical products.\n"
        f"Raw features:\n{cols}\n{fb}\n"
        "Propose up to 8 derived features grounded in domain physics/chemistry that should transfer across "
        "products. Use only the names above, numbers, + - * / ** and log, log1p, sqrt, exp, abs, minimum, maximum.\n"
        'Answer only JSON: [{"name": "<short>", "expr": "<formula>", "why": "<short>"}, ...]'
    )


def lofo_rmse(source: pd.DataFrame, cols: list[str], iterations: int = 200) -> float:
    """Leave-one-family-out RMSE on source products only (normalized by each held-out family's y sd)."""
    errs = []
    for g in sorted(source["process"].unique()):
        m = (source["process"] == g).to_numpy()
        if m.sum() < 5 or (~m).sum() < 5:
            continue
        model = _catboost().set_params(iterations=iterations)
        model.fit(source.loc[~m, cols].to_numpy(float), source.loc[~m, "y"].to_numpy(float))
        y = source.loc[m, "y"].to_numpy(float)
        pred = model.predict(source.loc[m, cols].to_numpy(float))
        errs.append(np.sqrt(np.mean((pred - y) ** 2)) / (np.std(y) or 1.0))
    return float(np.mean(errs)) if errs else float("nan")


def add_proposals(
    df: pd.DataFrame, proposals: list, features: list[str], prefix: str = "agent"
) -> tuple[pd.DataFrame, list[dict]]:
    out, valid = df.copy(), []
    for i, p in enumerate(proposals or []):
        if not isinstance(p, dict) or "expr" not in p:
            continue
        try:
            col = eval_expr(str(p["expr"]), df, features)
        except (ValueError, SyntaxError, TypeError):
            continue
        if np.isnan(col).mean() > 0.5 or np.nanstd(col) < 1e-12:
            continue
        name = f"{prefix}_{i}"
        out[name] = col
        valid.append({"col": name, "name": str(p.get("name", name)), "expr": str(p["expr"])})
    return out, valid


def score_proposals(
    source: pd.DataFrame, features: list[str], proposals: list, prefix: str = "agent"
) -> tuple[list[dict], float]:
    if isinstance(proposals, dict):  # some models wrap the list: {"features": [...]}
        proposals = next((v for v in proposals.values() if isinstance(v, list)), [])
    src, valid = add_proposals(source, proposals if isinstance(proposals, list) else [], features, prefix)
    base = lofo_rmse(src, features)
    for v in valid:
        v["lofo_rmse"] = lofo_rmse(src, features + [v["col"]])
    return valid, base


def feedback_text(valid: list[dict], base: float) -> str:
    lines = [f"raw features only: {base:.4f}"]
    lines += [f"{v['name']} = {v['expr']}: {v['lofo_rmse']:.4f}" for v in valid]
    return "\n".join(lines)


def select_features(valid: list[dict], base: float, max_keep: int = 6) -> list[dict]:
    good = sorted([v for v in valid if v["lofo_rmse"] < base * 0.995], key=lambda v: v["lofo_rmse"])
    return good[:max_keep]


def apply_features(df: pd.DataFrame, chosen: list[dict], features: list[str]) -> tuple[pd.DataFrame, list[str]]:
    out = df.copy()
    for v in chosen:
        out[v["col"]] = eval_expr(v["expr"], df, features)
    return out, [v["col"] for v in chosen]


# ---------- A4: free-form feature code, executed in an isolated sandbox ----------

CODE_HARNESS = """import json, sys
import numpy as np, pandas as pd
ns = {"np": np, "pd": pd}
exec(open(sys.argv[1]).read(), ns)
for name in ("source", "target"):  # each frame separately: no transductive statistics across products
    df = pd.read_csv(f"{sys.argv[2]}/{name}.csv")
    out = pd.DataFrame(ns["make_features"](df.copy())).select_dtypes("number").iloc[:, :8]
    if len(out) != len(df):
        raise ValueError("row count changed")
    out.to_csv(f"{sys.argv[2]}/{name}_out.csv", index=False)
"""


def code_prompt(dataset: str, source: pd.DataFrame, features: list[str]) -> str:
    desc = DESCRIPTIONS[dataset]
    cols = "\n".join(f"- {f!r}: {desc[f][0]} [{desc[f][1]}]; {_stats(source[f])}" for f in features)
    return (
        f"Target: {DESCRIPTIONS[dataset]['target']}. We predict it for a NEW product from very few batches, "
        "using related historical products.\n"
        f"DataFrame columns (raw process/material features, the target is NOT available):\n{cols}\n\n"
        "Write a Python function `make_features(df)` (numpy as np and pandas as pd are imported) that returns a "
        "DataFrame with at most 8 new numeric columns, grounded in domain physics/chemistry, that should transfer "
        "across products. It runs row-wise on one product family at a time; no file or network access.\n"
        "Answer only with one ```python code block."
    )


def extract_code(text: str) -> str:
    blocks = re.findall(r"```(?:python)?\n(.*?)```", text or "", flags=re.S)
    return max(blocks, key=len) if blocks else (text or "")


def local_runner(code: str, frames: dict[str, str], timeout: int = 60) -> dict[str, str]:
    """Subprocess runner for --quick/tests; on Modal the same harness runs in a network-less Sandbox."""
    import subprocess
    import sys
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        Path(d, "code.py").write_text(code)
        Path(d, "harness.py").write_text(CODE_HARNESS)
        for k, v in frames.items():
            Path(d, f"{k}.csv").write_text(v)
        subprocess.run(
            [sys.executable, f"{d}/harness.py", f"{d}/code.py", d], timeout=timeout, check=True, capture_output=True
        )
        return {k: Path(d, f"{k}_out.csv").read_text() for k in frames}


def code_features(
    code: str, source: pd.DataFrame, target: pd.DataFrame, features: list[str], runner=local_runner
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Run agent code on feature-only frames (labels never leave this process); returns frames with new columns."""
    import io

    frames = {"source": source[features].to_csv(index=False), "target": target[features].to_csv(index=False)}
    try:
        res = runner(code, frames)
        new_s, new_t = (pd.read_csv(io.StringIO(res[k])) for k in ("source", "target"))
    except Exception:
        return source, target, []
    cols = [c for c in new_s.columns if c in new_t.columns]
    names = [f"code_{i}" for i in range(len(cols))]
    s = source.copy()
    t = target.copy()
    for c, n in zip(cols, names, strict=True):
        s[n] = pd.to_numeric(new_s[c], errors="coerce").replace([np.inf, -np.inf], np.nan).to_numpy()
        t[n] = pd.to_numeric(new_t[c], errors="coerce").replace([np.inf, -np.inf], np.nan).to_numpy()
    keep = [n for n in names if s[n].isna().mean() <= 0.5 and s[n].std() > 1e-12]
    return s, t, keep
