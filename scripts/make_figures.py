"""Figures for the README, built from the summary CSVs in results/

uv run python scripts/make_figures.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

R = Path(__file__).resolve().parents[1] / "results"
OUT = R / "figures"
GREY, ORANGE, BLUE, GREEN = "#9aa0a6", "#e8710a", "#1a73e8", "#188038"
plt.rcParams.update(
    {
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "legend.frameon": False,
    }
)


def _line(ax, x, y, color, label, **kw):
    ax.plot(x, y, marker="o", lw=2.4, ms=6, color=color, label=label, **kw)


def _gain(ax, x, y_from, y_to, what, text_dx=0.25):
    ax.annotate("", xy=(x, y_to), xytext=(x, y_from), arrowprops={"arrowstyle": "->", "color": BLUE, "lw": 1.8})
    txt = f"−{(1 - y_to / y_from) * 100:.0f} % error\n{what}"
    ax.text(x + text_dx, (y_from + y_to) / 2, txt, color=BLUE, weight="bold", va="center")


def hero() -> None:
    pt = pd.read_csv(R / "v5" / "summary_pharma_transfer.csv")
    pt = pt[pt["method"] == "tabicl_transfer"]
    ph = pd.read_csv(R / "v6" / "summary_physics.csv")
    nb = pd.read_csv(R / "v4" / "summary_neighbors_steelbench.csv")
    m4 = pd.read_csv(R / "v4" / "summary_moat.csv")
    m6 = pd.read_csv(R / "v6" / "summary_moat_pharma.csv")

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    ax = axes[0]
    for var, c, lab in [
        ("none", GREY, "no history (target batches only)"),
        ("all", ORANGE, "TabICL, all history"),
    ]:
        g = pt[pt["variant"] == var].sort_values("n")
        _line(ax, g["n"], g["rmse_norm"], c, lab)
    g = pt[pt["variant"] == "adaptive"].sort_values("n")
    _line(ax, g["n"], g["rmse_norm"], BLUE, "selected context")
    y0 = pt[(pt["variant"] == "none") & (pt["n"] == 1)]["rmse_norm"].iloc[0]
    y1 = g[g["n"] == 1]["rmse_norm"].iloc[0]
    _gain(ax, 1, y0, y1, "from related products")
    ax.set_title("Pharma plant: new product, first batches")
    ax.set_xlabel("trial batches of the new product")
    ax.set_ylabel("error (RMSE / target sd)")
    ax.legend(loc="upper right", fontsize=9)

    ax = axes[1]
    g = nb[nb["variant"] == "none"].dropna(subset=["mean"]).sort_values("n")
    _line(ax, g["n"], g["mean"], GREY, "no history")
    v = ph[(ph["dataset"] == "steel") & (ph["feature_set"] == "raw") & (ph["mode"] == "vanilla_all")].sort_values("n")
    s = ph[(ph["dataset"] == "steel") & (ph["feature_set"] == "physics") & (ph["mode"] == "stack_adaptive")]
    s = s.sort_values("n")
    _line(ax, v["n"], v["rmse_norm"], ORANGE, "TabICL, raw features, all history")
    _line(ax, s["n"], s["rmse_norm"], BLUE, "metallurgy features + selected context")
    _gain(
        ax,
        0,
        v[v["n"] == 0]["rmse_norm"].iloc[0],
        s[s["n"] == 0]["rmse_norm"].iloc[0],
        "vs raw + all history",
        text_dx=0.9,
    )
    ax.set_title("Steel grades: before and after the first heats")
    ax.set_xlabel("trial batches of the new grade")
    ax.legend(loc="upper right", fontsize=9)

    ax = axes[2]
    a = m4[(m4["n"] == 0) & (m4["mode"] == "topk3_from_pool")].dropna().sort_values("library_size")
    b = m6[(m6["n"] == 0) & (m6["mode"] == "adaptive")].sort_values("M")
    _line(ax, a["library_size"], a["rmse_norm"], BLUE, "steel (SteelBench)")
    _line(ax, b["M"], b["rmse_norm"], GREEN, "pharma")
    for d, x, y in [(a, "library_size", "rmse_norm"), (b, "M", "rmse_norm")]:
        first, last = d.iloc[0], d.iloc[-1]
        ax.text(last[x] - 0.3, last[y] + 0.06, f"−{(1 - last[y] / first[y]) * 100:.0f} %", weight="bold", ha="right")
    ax.set_title("More historical products, better cold start")
    ax.set_xlabel("historical products in the library")
    ax.set_ylabel("error before the first batch")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "first_batches.png", dpi=160)
    plt.close(fig)


def safety() -> None:
    ab = pd.read_csv(R / "v5" / "summary_abstention.csv")
    rel = pd.read_csv(R / "v6" / "summary_release.csv")
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))

    ax = axes[0]
    sub = ab[(ab["regime"] == "foreign_only") & (ab["n"] == 1)]
    labels, w = ["pharma", "steel"], 0.36
    for i, (var, c, lab) in enumerate([("all", ORANGE, "use all history"), ("abstain_q75", BLUE, "abstain")]):
        vals = [sub[(sub["dataset"] == d) & (sub["variant"] == var)]["rmse_norm"].iloc[0] for d in labels]
        ax.bar([j + (i - 0.5) * w for j in range(2)], vals, w, color=c, label=lab)
    ax.set_xticks(range(2), labels)
    ax.set_title("Only unrelated history available (n=1)")
    ax.set_ylabel("error (RMSE / target sd)")
    ax.set_ylim(0, 2.0)
    ax.legend(fontsize=9, loc="upper center", ncol=2)

    ax = axes[1]
    systems = [
        ("vanilla_tabicl_raw", ORANGE, "raw TabICL quantiles"),
        ("stack_tabicl_cvplus", BLUE, "TabICL + CV+"),
    ]
    for i, (sys_, c, lab) in enumerate(systems):
        g = rel[(rel["system"] == sys_) & (rel["n"] == 5)]
        ax.bar(
            [j + (i - 0.5) * w for j in range(2)],
            [g[g["dataset"] == d]["cov80"].iloc[0] for d in labels],
            w,
            color=c,
            label=lab,
        )
    ax.axhline(0.8, ls="--", color="k", lw=1)
    ax.text(1.45, 0.805, "promised 80 %", ha="right", va="bottom", fontsize=9)
    ax.set_ylim(0.6, 0.92)
    ax.set_xticks(range(2), labels)
    ax.set_title("Do the 80 % intervals hold? (n=5)")
    ax.set_ylabel("actual coverage")
    ax.legend(fontsize=9, loc="upper left")

    ax = axes[2]
    g = rel[(rel["dataset"] == "pharma") & (rel["n"] == 5)].set_index("system")
    names = {
        "vanilla_tabicl_raw": "TabICL raw",
        "stack_catboost_cvplus": "CatBoost + CV+",
        "stack_tabicl_cvplus": "TabICL + CV+",
    }
    cols = [ORANGE, GREY, BLUE]
    x = range(len(names))
    ax.bar(x, [g.loc[k, "false_release_rate"] * 100 for k in names], color=cols)
    for j, k in enumerate(names):
        ax.text(
            j,
            g.loc[k, "false_release_rate"] * 100 + 0.1,
            f"{g.loc[k, 'oos_caught_rate'] * 100:.0f} % OOS caught",
            ha="center",
            fontsize=9,
        )
    ax.set_xticks(list(x), list(names.values()))
    ax.set_title("Go/No-Go release, pharma (n=5)")
    ax.set_ylabel("out-of-spec batches released (%)")
    ax.set_ylim(0, g["false_release_rate"].max() * 100 * 1.2)
    fig.tight_layout()
    fig.savefig(OUT / "intervals_release.png", dpi=160)
    plt.close(fig)


def agents() -> None:
    p = R / "v7" / "summary_agents.csv"
    if not p.exists():
        return
    t = pd.read_csv(p)
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    for ax, (exp, n, title, base) in zip(
        axes,
        [
            ("a1", 0, "A1 onboarding a scrambled plant export (n=0)", ["oracle", "naive"]),
            ("a2", 0, "A2 finding corrupted history (n=0)", ["clean", "no_cleaning", "mmd_abstain", "rule"]),
            ("a4", 3, "A3/A4 LLM-proposed features (n=3)", ["raw", "physics"]),
        ],
        strict=True,
    ):
        exps = [exp, "a3"] if exp == "a4" else [exp]
        g = t[t["exp"].isin(exps) & (t["n"] == n)]
        g = g.assign(label=g["system_model"] + g["exp"].map({"a3": "", "a4": " (code)", "a1": "", "a2": ""}))
        g = g.groupby("label")["rmse_norm"].mean().sort_values()
        colors = [GREY if k.split(" ")[0] in base else BLUE for k in g.index]
        ax.barh(g.index, g.values, color=colors)
        ax.set_title(title)
        ax.set_xlabel("error (RMSE / target sd), pharma + steel")
        ax.set_xlim(g.min() * 0.9, g.max() * 1.03)
    fig.tight_layout()
    fig.savefig(OUT / "agents.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    hero()
    safety()
    agents()
    print("figures ->", OUT)
