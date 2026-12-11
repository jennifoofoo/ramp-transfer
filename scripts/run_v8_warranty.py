"""v8 (Track C): strict temporal device-type cold start on the sp2020 repair log.

E1 cold-start learning curve vs strong baselines, E2 shortcut audit (servicepoint), E3 cycle-time intervals,
E4 selective automation (traffic light), E5 customer-facing targets. One job per held-out device type.

Quick CPU run:   uv run python scripts/run_v8_warranty.py --quick
Single device:   uv run python scripts/run_v8_warranty.py --job AB52
Report:          uv run python scripts/run_v8_warranty.py --report
"""

from __future__ import annotations

import argparse
import glob
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ramp_transfer import warranty as w
from ramp_transfer.conformal import cqr, mondrian_thresholds, online_selective, selective_threshold
from ramp_transfer.models import fit_predict_proba, fit_predict_quantiles
from ramp_transfer.stats import clopper_pearson, mean_ci, paired_auc_ci, safe_auc

OUT_DEFAULT = Path(__file__).resolve().parents[1] / "results" / "v8"
MAIN_TARGETS = ["y_sla_miss", "y_needs_part"]
EXTRA_TARGETS = ["y_status_after", "y_cost_estimate", "y_nff_proxy"]
CFG = {
    True: dict(n_devices=4, n_late=1, n_grid=(0, 10, 50), n_max=50, late_grid=(0, 10, 30), late_max=30,
               max_ctx=1500, max_test=300, audit_n=(0,)),
    False: dict(min_cases=300, n_grid=(0, 10, 50, 200), n_max=200, late_grid=(0, 10, 30), late_max=30,
                max_ctx=3000, max_test=800, audit_n=(0, 50)),
}


def device_plan(cases: pd.DataFrame, quick: bool) -> list[tuple[str, str]]:
    cfg = CFG[quick]
    late = w.late_launches(cases)
    if quick:
        top = w.eligible_devices(cases, 300)[: cfg["n_devices"]]
        return [(d, "known") for d in top] + [(d, "late") for d in late[: cfg["n_late"]]]
    return [(d, "known") for d in w.eligible_devices(cases, cfg["min_cases"])] + [(d, "late") for d in late]


def features(use_sp: bool) -> list[str]:
    return w.BASE_FEATURES + (w.SP_COLS if use_sp else []) + ["is_target"]


def _ctx(src: pd.DataFrame, tr: pd.DataFrame) -> pd.DataFrame:
    return pd.concat([src.assign(is_target=0.0), tr.assign(is_target=1.0)])


def _x(df: pd.DataFrame, feats: list[str]) -> np.ndarray:
    return df[feats].to_numpy(float)


def base_sp(ctx: pd.DataFrame, test: pd.DataFrame, target: str) -> np.ndarray:
    """No-ML baseline: recent event rate of the servicepoint."""
    rate = ctx.groupby("sp")[target].mean()
    return test["sp"].map(rate).fillna(ctx[target].mean()).to_numpy(float)


def predict(method: str, src, tr, te, target: str, use_sp: bool) -> np.ndarray:
    if "is_target" not in te:
        te = te.assign(is_target=1.0)
    feats = features(use_sp)
    if method == "base_sp":
        return base_sp(_ctx(src, tr), te, target)
    ctx = tr.assign(is_target=1.0) if method.endswith("_target") else _ctx(src, tr)
    if len(ctx) < 10 and method.endswith("_target"):
        return np.full(len(te), ctx[target].mean() if len(ctx) else 0.5)
    return fit_predict_proba(method, _x(ctx, feats), ctx[target].to_numpy(), _x(te, feats))


def within_sp_auc(te: pd.DataFrame, y: np.ndarray, p: np.ndarray, min_n: int = 30) -> float:
    aucs = [safe_auc(y[m], p[m]) for s in te["sp"].unique() if (m := (te["sp"] == s).to_numpy()).sum() >= min_n]
    aucs = [a for a in aucs if np.isfinite(a)]
    return float(np.mean(aucs)) if aucs else float("nan")


def example_leakage(ctx: pd.DataFrame, te: pd.DataFrame, feats: list[str]) -> float:
    """Share of test feature vectors that also occur in the context."""
    seen = set(map(tuple, np.round(_x(ctx, feats), 6)))
    return float(np.mean([tuple(r) in seen for r in np.round(_x(te, feats), 6)]))


def time_split(ctx: pd.DataFrame, cal_frac: float = 0.25) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Earlier part fits the model, the most recently finished part calibrates it."""
    ctx = ctx.sort_values("done", kind="stable")
    k = int(len(ctx) * (1 - cal_frac))
    return ctx.iloc[:k], ctx.iloc[k:]


def cls_rows(device, kind, cases, cfg, n_grid, n_max) -> tuple[list[dict], list[dict]]:
    rows, pairs = [], []
    methods = ["base_sp", "catboost_target", "tabicl_target", "catboost_pooled", "tabicl_transfer"]
    for n in n_grid:
        src, tr, te = w.cold_start_split(cases, device, n, n_max, cfg["max_ctx"], cfg["max_test"])
        audit = n in cfg["audit_n"] or n == n_grid[-1]
        for target in MAIN_TARGETS + EXTRA_TARGETS:
            y = te[target].to_numpy()
            main = target in MAIN_TARGETS
            runs = [(m, True, "full") for m in (methods if main else ["base_sp", "catboost_pooled", "tabicl_transfer"])]
            if main and audit:
                runs += [("catboost_pooled", False, "no_sp"), ("tabicl_transfer", False, "no_sp")]
            if not main and n not in cfg["audit_n"]:
                continue
            preds = {}
            for m, use_sp, variant in runs:
                p = predict(m, src, tr, te, target, use_sp)
                preds[(m, variant)] = p
                rows.append(dict(device=device, kind=kind, target=target, n=n, method=m, variant=variant,
                                 auc=safe_auc(y, p), auc_within_sp=within_sp_auc(te, y, p),
                                 brier=float(np.mean((p - y) ** 2)), n_test=len(te), pos_rate=float(y.mean()),
                                 n_ctx=len(src) + len(tr)))
            if main and n == 0:
                ctx = _ctx(src, tr)
                perm = src.assign(**{target: np.random.default_rng(0).permutation(src[target].to_numpy())})
                p = predict("tabicl_transfer", perm, tr, te, target, True)
                rows.append(dict(device=device, kind=kind, target=target, n=n, method="tabicl_transfer",
                                 variant="label_perm", auc=safe_auc(y, p), n_test=len(te),
                                 leak_full=example_leakage(ctx, te.assign(is_target=0.0), features(True)),
                                 leak_no_sp=example_leakage(ctx, te.assign(is_target=0.0), features(False))))
                for s in te["sp"].unique():
                    m_te = (te["sp"] == s).to_numpy()
                    if m_te.sum() < 30 or len(np.unique(y[m_te])) < 2:
                        continue
                    for meth in ["catboost_pooled", "tabicl_transfer"]:
                        p = predict(meth, src[src["sp"] != s], tr[tr["sp"] != s], te[m_te], target, False)
                        rows.append(dict(device=device, kind=kind, target=target, n=n, method=meth,
                                         variant=f"leave_sp_out:{s}", auc=safe_auc(y[m_te], p), n_test=int(m_te.sum())))
            a = preds.get(("tabicl_transfer", "full"))
            for rival in ["catboost_pooled", "base_sp", "tabicl_target"]:
                if a is not None and (rival, "full") in preds:
                    d, lo, hi = paired_auc_ci(y, a, preds[(rival, "full")])
                    pairs.append(dict(device=device, kind=kind, target=target, n=n, rival=rival,
                                      diff=d, ci_lo=lo, ci_hi=hi))
    return rows, pairs


def reg_rows(device, kind, cases, cfg, n_grid, n_max) -> list[dict]:
    rows = []
    target, alpha = w.REG_TARGET, 0.2
    for n in sorted({n_grid[0], n_grid[-1]}):
        src, tr, te = w.cold_start_split(cases, device, n, n_max, cfg["max_ctx"], cfg["max_test"])
        ctx, te = _ctx(src, tr), te.assign(is_target=1.0)
        fit, cal = time_split(ctx)
        y = te[target].to_numpy()
        for use_sp in [True, False]:
            f = features(use_sp)
            out = {}
            q = fit_predict_quantiles("tabicl", _x(ctx, f), ctx[target].to_numpy(), _x(te, f))
            out["tabicl_raw"] = (q[:, 0], q[:, 1], q[:, 2])
            for m in ["tabicl", "catboost"]:
                q = fit_predict_quantiles(m, _x(fit, f), fit[target].to_numpy(), _x(pd.concat([cal, te]), f))
                qc, qt = q[: len(cal)], q[len(cal):]
                lo, hi = cqr(qc[:, 0], qc[:, 2], cal[target].to_numpy(), qt[:, 0], qt[:, 2], alpha)
                out[f"{m}_cqr"] = (lo, qt[:, 1], hi)
            for m, (lo, med, hi) in out.items():
                inside = (y >= lo) & (y <= hi)
                per_sp = [inside[(te["sp"] == s).to_numpy()].mean() for s in te["sp"].unique()
                          if (te["sp"] == s).sum() >= 30]
                rows.append(dict(device=device, kind=kind, n=n, method=m, use_sp=use_sp, coverage=inside.mean(),
                                 worst_sp_coverage=min(per_sp) if per_sp else np.nan,
                                 width_median=float(np.median(hi - lo)), mae_p50=float(np.mean(np.abs(y - med))),
                                 n_test=len(te)))
    return rows


def sel_rows(device, kind, cases, cfg, n_grid, n_max, max_err: float = 0.05) -> list[dict]:
    rows = []
    for n in sorted({n_grid[0], min(50, n_grid[-1])}):
        src, tr, te = w.cold_start_split(cases, device, n, n_max, cfg["max_ctx"], cfg["max_test"])
        ctx = _ctx(src, tr)
        fit, cal = time_split(ctx)
        assert cal["done"].max() < te["t0"].min()
        for target in MAIN_TARGETS:
            y_cal, y_te = cal[target].to_numpy(), te[target].to_numpy()
            for m, use_sp in [("base_sp", True), ("catboost_pooled", True), ("tabicl_transfer", True),
                              ("catboost_pooled", False), ("tabicl_transfer", False)]:
                both = pd.concat([cal, te.assign(is_target=1.0)])
                p_fit_src, p_fit_tr = fit[fit["is_target"] == 0], fit[fit["is_target"] == 1]
                p = predict(m, p_fit_src.drop(columns="is_target"), p_fit_tr.drop(columns="is_target"),
                            both, target, use_sp)
                pc, pt = p[: len(cal)], p[len(cal):]
                conf_c, conf_t = np.maximum(pc, 1 - pc), np.maximum(pt, 1 - pt)
                ok_c, ok_t = (pc >= 0.5) == y_cal, (pt >= 0.5) == y_te
                cuts = {"global": selective_threshold(conf_c, ok_c, max_err)}
                mt = mondrian_thresholds(conf_c, ok_c, cal["sp"].to_numpy(), max_err)
                for name in ["global", "mondrian_sp"]:
                    if name == "global":
                        auto = conf_t >= cuts["global"]
                    else:
                        auto = conf_t >= np.array([mt.get(s, mt["__global__"]) for s in te["sp"]])
                    k, na = int((~ok_t[auto]).sum()), int(auto.sum())
                    per_sp = [(~ok_t[auto & (te["sp"] == s).to_numpy()]).mean() for s in te["sp"].unique()
                              if (auto & (te["sp"] == s).to_numpy()).sum() >= 20]
                    order = np.argsort(-conf_t, kind="stable")
                    aurc = float(np.mean(np.cumsum(~ok_t[order]) / np.arange(1, len(order) + 1)))
                    rows.append(dict(device=device, kind=kind, target=target, n=n, method=m, use_sp=use_sp,
                                     rule=name, auto_rate=na / len(te), err_auto=k / na if na else np.nan,
                                     err_auto_upper=clopper_pearson(k, na)[1], worst_sp_err=max(per_sp, default=np.nan),
                                     accuracy_all=float(ok_t.mean()), aurc=aurc, n_test=len(te)))
    return rows


def online_rows(device, kind, cases, cfg, n_max, max_err: float = 0.05) -> list[dict]:
    """E6: static green-light cut from the calibration window vs. the same cut tracked online with delayed labels."""
    rows = []
    src, tr, te = w.cold_start_split(cases, device, 0, n_max, cfg["max_ctx"], cfg["max_test"])
    te = te.sort_values("t0", kind="stable").assign(is_target=1.0)
    fit, cal = time_split(_ctx(src, tr))
    late = np.arange(len(te)) >= len(te) // 2
    t_pred, t_label = te["t0"].to_numpy().astype("int64"), te["done"].to_numpy().astype("int64")
    for target in MAIN_TARGETS:
        y_cal, y_te = cal[target].to_numpy(), te[target].to_numpy()
        for m, use_sp in [("catboost_pooled", True), ("catboost_pooled", False), ("tabicl_transfer", True),
                          ("tabicl_transfer", False)]:
            p = predict(m, fit[fit["is_target"] == 0].drop(columns="is_target"),
                        fit[fit["is_target"] == 1].drop(columns="is_target"), pd.concat([cal, te]), target, use_sp)
            pc, pt = p[: len(cal)], p[len(cal):]
            conf_c, conf_t = np.maximum(pc, 1 - pc), np.maximum(pt, 1 - pt)
            ok_c, ok_t = (pc >= 0.5) == y_cal, (pt >= 0.5) == y_te
            thr0 = min(selective_threshold(conf_c, ok_c, max_err), 1.0)
            rules = {"static": conf_t >= thr0,
                     "online_g0.01": online_selective(conf_t, ok_t, t_pred, t_label, thr0, max_err, 0.01)[0],
                     "online_g0.05": online_selective(conf_t, ok_t, t_pred, t_label, thr0, max_err, 0.05)[0]}
            for rule, auto in rules.items():
                k, na = int((~ok_t[auto]).sum()), int(auto.sum())
                kl, nl = int((~ok_t[auto & late]).sum()), int((auto & late).sum())
                rows.append(dict(device=device, kind=kind, target=target, method=m, use_sp=use_sp, rule=rule,
                                 auto_rate=na / len(te), err_auto=k / na if na else np.nan,
                                 err_auto_upper=clopper_pearson(k, na)[1], auto_rate_late=nl / late.sum(),
                                 err_auto_late=kl / nl if nl else np.nan, n_test=len(te)))
    return rows


def run_job(device: str, quick: bool = False, out: Path = OUT_DEFAULT, exps: str = "cls,reg,sel") -> Path:
    cases = w.load_cases()
    cfg = CFG[quick]
    kind = "late" if device in w.late_launches(cases) else "known"
    n_grid, n_max = (cfg["late_grid"], cfg["late_max"]) if kind == "late" else (cfg["n_grid"], cfg["n_max"])
    out.mkdir(parents=True, exist_ok=True)
    t = time.time()
    if "cls" in exps:
        rows, pairs = cls_rows(device, kind, cases, cfg, n_grid, n_max)
        pd.DataFrame(rows).to_csv(out / f"cls_{device}.csv", index=False)
        pd.DataFrame(pairs).to_csv(out / f"pairs_{device}.csv", index=False)
    if "reg" in exps:
        pd.DataFrame(reg_rows(device, kind, cases, cfg, n_grid, n_max)).to_csv(out / f"reg_{device}.csv", index=False)
    if "sel" in exps:
        pd.DataFrame(sel_rows(device, kind, cases, cfg, n_grid, n_max)).to_csv(out / f"sel_{device}.csv", index=False)
    if "online" in exps:
        pd.DataFrame(online_rows(device, kind, cases, cfg, n_max)).to_csv(out / f"online_{device}.csv", index=False)
    print(f"{device} ({kind}) done in {time.time() - t:.0f}s", flush=True)
    return out


def all_jobs(quick: bool = False) -> list[str]:
    return [d for d, _ in device_plan(w.load_cases(), quick)]


def _load(out: Path, prefix: str) -> pd.DataFrame:
    files = sorted(glob.glob(str(out / f"{prefix}_*.csv")))
    frames = [pd.read_csv(f) for f in files if Path(f).stat().st_size > 1]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _fmt(df: pd.DataFrame) -> str:
    if not len(df):
        return "_no rows_"
    cell = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)  # noqa: E731
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    return "\n".join(lines + ["| " + " | ".join(cell(v) for v in r) + " |" for r in df.itertuples(index=False)])


def report(out: Path = OUT_DEFAULT) -> None:
    cls, pairs, reg, sel, onl = (_load(out, p) for p in ["cls", "pairs", "reg", "sel", "online"])
    md = ["# v8 / Track C: sp2020 strict cold start", ""]
    if len(cls):
        full = cls[cls["variant"].isin(["full", "no_sp"])]
        main = full[full["target"].isin(MAIN_TARGETS)]
        t1 = (main.groupby(["target", "kind", "n", "method", "variant"])
              .agg(devices=("auc", "size"), auc_median=("auc", "median"), auc_worst=("auc", "min"),
                   auc_within_sp=("auc_within_sp", "median"), brier=("brier", "median")).reset_index())
        md += ["## E1/E2: AUC over held-out device types (median, worst device, median within-servicepoint AUC)", "",
               _fmt(t1), ""]
        if len(pairs):
            agg = []
            for (tg, kd, n, rv), g in pairs.groupby(["target", "kind", "n", "rival"]):
                m, lo, hi = mean_ci(g["diff"].to_numpy())
                agg.append(dict(target=tg, kind=kd, n=n, rival=rv, devices=len(g), mean_diff=m, ci_lo=lo, ci_hi=hi,
                                devices_sig_better=int((g["ci_lo"] > 0).sum()),
                                devices_sig_worse=int((g["ci_hi"] < 0).sum())))
            md += ["## E1: AUC(TabICL transfer) minus rival, mean over devices with 95 % bootstrap CI", "",
                   _fmt(pd.DataFrame(agg)), ""]
        perm = cls[cls["variant"] == "label_perm"]
        lso = cls[cls["variant"].str.startswith("leave_sp_out", na=False)]
        audit = (perm.groupby("target").agg(perm_auc_median=("auc", "median"), leak_full=("leak_full", "mean"),
                                            leak_no_sp=("leak_no_sp", "mean")).reset_index())
        lso_t = lso.groupby(["target", "method"]).agg(sp_tests=("auc", "size"), auc_median=("auc", "median"),
                                                       auc_worst=("auc", "min")).reset_index()
        md += ["## E2: sanity checks (label permutation, example leakage)", "", _fmt(audit), "",
               "## E2: leave-servicepoint-out (n=0, no servicepoint features, test on one unseen servicepoint)", "",
               _fmt(lso_t), ""]
        extra = full[full["target"].isin(EXTRA_TARGETS)]
        t5 = (extra.groupby(["target", "n", "method"])
              .agg(devices=("auc", "size"), auc_median=("auc", "median"), auc_within_sp=("auc_within_sp", "median"),
                   pos_rate=("pos_rate", "median")).reset_index())
        md += ["## E5: customer-facing proxy targets", "", _fmt(t5), ""]
        _plot(main, out)
    if len(reg):
        t3 = (reg.groupby(["n", "method", "use_sp"])
              .agg(devices=("coverage", "size"), coverage=("coverage", "median"),
                   coverage_worst_device=("coverage", "min"), worst_sp_coverage=("worst_sp_coverage", "median"),
                   width_days=("width_median", "median"), mae_p50_days=("mae_p50", "median")).reset_index())
        md += ["## E3: y_cycle_days 80 % intervals (P10-P90), medians over devices", "", _fmt(t3), ""]
    if len(sel):
        t4 = (sel.groupby(["target", "n", "method", "use_sp", "rule"])
              .agg(devices=("auto_rate", "size"), auto_rate=("auto_rate", "median"), err_auto=("err_auto", "median"),
                   err_auto_worst_device=("err_auto", "max"), worst_sp_err=("worst_sp_err", "median"),
                   aurc=("aurc", "median")).reset_index())
        md += ["## E4: green light = automatic decision, cut chosen on the calibration window for <= 5 % error "
               "(upper 95 % Clopper-Pearson bound)", "", _fmt(t4), ""]
    if len(onl):
        t6 = (onl.groupby(["target", "method", "use_sp", "rule"])
              .agg(devices=("auto_rate", "size"), auto_rate=("auto_rate", "median"), err_auto=("err_auto", "median"),
                   err_auto_late=("err_auto_late", "median"), err_late_worst=("err_auto_late", "max"),
                   devices_late_over_5pct=("err_auto_late", lambda e: int((e > 0.05).sum())),
                   auto_rate_late=("auto_rate_late", "median")).reset_index())
        md += ["## E6: green light under drift, static cut vs. online-tracked cut (ACI-style, delayed labels; "
               "late = second half of the test window)", "", _fmt(t6), ""]
    (out / "summary.md").write_text("\n".join(md))
    print("\n".join(md))


def _plot(main: pd.DataFrame, out: Path) -> None:
    known = main[main["kind"] == "known"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, target in zip(axes, MAIN_TARGETS, strict=True):
        g = known[known["target"] == target]
        for (m, v), s in g.groupby(["method", "variant"]):
            c = s.groupby("n")["auc"].median()
            ax.plot(c.index, c.values, marker="o", ls="--" if v == "no_sp" else "-", label=f"{m} ({v})")
        ax.set_title(target)
        ax.set_xlabel("claims of the new device type in context")
        ax.set_xscale("symlog", linthresh=10)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("median AUC over held-out device types")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "e1_cold_start.png", dpi=150)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--job")
    ap.add_argument("--exps", default="cls,reg,sel")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    out = a.out or (OUT_DEFAULT.parent / "v8_quick" if a.quick else OUT_DEFAULT)
    if a.report:
        report(out)
        return
    for job in [a.job] if a.job else all_jobs(a.quick):
        run_job(job, quick=a.quick, out=out, exps=a.exps)
    report(out)


if __name__ == "__main__":
    main()
