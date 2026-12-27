"""v17: is transfer better than just predicting an average?

uv run python scripts/run_v17_baselines.py [--job pharma:code_17] [--report]
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ramp_transfer import concrete, pharma, steelbench
from ramp_transfer.models import BASELINES, _tabicl, fit_predict
from ramp_transfer.stats import mean_ci

OUT = Path(__file__).resolve().parents[1] / "results" / "v17"
DATA = {
    "concrete": (concrete, concrete.load_concrete),
    "steel": (steelbench, steelbench.load_steelbench),
    "pharma": (pharma, pharma.load_pharma),
}
MODELS = ["tabicl_target", "catboost_pooled", "tabicl_transfer"]


def errors(mu, y):
    """RMSE / sd, split into level (mean offset) and rest: total^2 = level^2 + rest^2."""
    e, sd = mu - y, y.std()
    rank = pd.Series(mu).corr(pd.Series(y), method="spearman") if np.ptp(mu) > 1e-9 else np.nan
    return dict(total=np.sqrt(np.mean(e**2)) / sd, level=abs(e.mean()) / sd, rest=e.std() / sd, rank=rank)


def all_jobs():
    jobs = [f"concrete:{f}" for f in concrete.FAMILIES]
    for name in ["steel", "pharma"]:
        mod, load = DATA[name]
        jobs += [f"{name}:{f}" for f in mod.target_families(load())]
    return jobs


def run_job(job, out=OUT, splits=3, reps=3, n_list=(0, 1, 3, 10), models=MODELS):
    path = out / "partial" / f"{job.replace(':', '_')}.csv"
    if path.exists():
        return
    name, family = job.split(":")
    mod, load = DATA[name]
    src, tgt = mod.split_family(load(), family)
    rows = []
    for sp in range(splits):
        te = mod.grouped_test_idx(tgt, 0.3, sp)
        pool = np.setdiff1d(np.arange(len(tgt)), te)
        test = tgt.iloc[te].reset_index(drop=True)
        for n in n_list:
            if n > len(pool):
                continue
            for rep in range(reps if n else 1):
                pick = np.random.default_rng([sp, n, rep]).choice(pool, n, replace=False)
                train = tgt.iloc[pick].reset_index(drop=True)
                for m in [*BASELINES, *models]:
                    if n == 0 and m in ("target_mean", "tabicl_target"):
                        continue
                    mu = fit_predict(m, src, train, test, mod.FEATURES)[0]
                    rows.append(dict(dataset=name, target=family, split=sp, n=n, rep=rep, method=m,
                                     **errors(mu, test["y"].to_numpy(float))))
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    print(job, "done", flush=True)


def report(out=OUT):
    df = pd.concat(pd.read_csv(p) for p in sorted((out / "partial").glob("*.csv")))
    # one number per product first, products count equally
    per = df.groupby(["dataset", "n", "target", "method"])[["total", "level", "rest", "rank"]].mean()
    per.round(4).to_csv(out / "per_product.csv")
    summary = per.groupby(["dataset", "n", "method"]).mean().round(3)
    summary.to_csv(out / "summary.csv")
    wide, rows = per["total"].unstack("method"), []
    for (d, n), g in wide.groupby(level=["dataset", "n"]):
        for rival in ["shrunk_mean", "catboost_pooled"]:
            diff = (g["tabicl_transfer"] - g[rival]).to_numpy()
            m, lo, hi = mean_ci(diff)
            rows.append(dict(dataset=d, n=n, rival=rival, diff=m, lo=lo, hi=hi,
                             better=int((diff < 0).sum()), products=len(diff)))
    ci = pd.DataFrame(rows).round(3)
    ci.to_csv(out / "tabicl_vs.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    style = {"source_mean": ("#c0c4c9", ":"), "target_mean": ("#9aa0a6", "--"), "shrunk_mean": ("#3c4043", "--"),
             "catboost_pooled": ("#e8710a", "-"), "tabicl_transfer": ("#1a73e8", "-")}
    for ax, d in zip(axes, DATA, strict=True):
        for m, (c, ls) in style.items():
            g = summary.loc[d].xs(m, level="method")["total"]
            ax.plot(g.index, g.values, color=c, ls=ls, marker="o", label=m)
        ax.axhline(1, color="k", lw=0.8)
        ax.set_title(d)
        ax.set_xlabel("batches of the new product")
    axes[0].set_ylabel("error (RMSE / target sd)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "baselines.png", dpi=150)
    print(summary.to_string(), "\n", ci.to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--part", default="0/1", help="i/k: run every k-th job, starting at i")
    ap.add_argument("--device", help="cpu, mps or cuda")
    a = ap.parse_args()
    if a.device:
        _tabicl().set_params(device=a.device)
    if not a.report:
        i, k = map(int, a.part.split("/"))
        for j in [a.job] if a.job else all_jobs()[i::k]:
            run_job(j)
    else:
        report()


if __name__ == "__main__":
    main()
