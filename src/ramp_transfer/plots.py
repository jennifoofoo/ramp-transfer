"""Learning curve and interval-quality plots."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from ramp_transfer.models import LABELS  # noqa: E402

COLORS = {
    "gbm_target": "#9e9e9e",
    "gp_target": "#6d8fb3",
    "tabicl_target": "#2b6cb0",
    "tabicl_transfer": "#d9480f",
    "gbm_pooled": "#8a6d3b",
    "delta_gp": "#2f9e44",
    "gp_pooled": "#7048e8",
    "tabicl_gated": "#f08c00",
    "catboost_target": "#868e96",
    "catboost_pooled": "#1098ad",
    "tabpfn_transfer": "#c2255c",
}


def learning_curve(df: pd.DataFrame, path: Path, panel: str = "rho", methods: list[str] | None = None) -> None:
    if methods is not None:
        df = df[df["method"].isin(methods)]
    keys = sorted(df[panel].unique(), reverse=True)
    fig, axes = plt.subplots(1, len(keys), figsize=(4.2 * len(keys), 3.8), sharey=True, squeeze=False)
    axes = axes[0]
    for ax, key in zip(axes, keys, strict=True):
        sub = df[df[panel] == key]
        for method, g in sub.groupby("method"):
            q = g.groupby("n")["rmse_norm"].quantile([0.25, 0.5, 0.75]).unstack()
            ax.plot(q.index, q[0.5], marker="o", color=COLORS[method], label=LABELS[method])
            ax.fill_between(q.index, q[0.25], q[0.75], color=COLORS[method], alpha=0.12)
        ax.set_xscale("log")
        ax.set_xticks(sorted(sub["n"].unique()), labels=sorted(sub["n"].unique()))
        ax.set_title(f"Ähnlichkeit rho = {key}" if panel == "rho" else f"Ziel: {key}")
        ax.set_xlabel("Batches im neuen Prozess")
        ax.axhline(1.0, color="black", lw=0.6, ls=":")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Fehler (RMSE / Std. des Ziels)")
    axes[0].legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def coverage(df: pd.DataFrame, path: Path, nominal: float = 0.8, panel: str = "rho") -> None:
    sub = df.dropna(subset=["cov_conformal"])
    keys = sorted(sub[panel].unique(), reverse=True)
    fig, axes = plt.subplots(2, len(keys), figsize=(4.2 * len(keys), 6), sharey="row", squeeze=False)
    for j, key in enumerate(keys):
        s = sub[sub[panel] == key]
        for method, g in s.groupby("method"):
            m = g.groupby("n")[["cov_conformal", "width_conformal"]].mean()
            axes[0, j].plot(m.index, m["cov_conformal"], marker="o", color=COLORS[method], label=LABELS[method])
            axes[1, j].plot(m.index, m["width_conformal"], marker="o", color=COLORS[method])
        axes[0, j].axhline(nominal, color="black", lw=0.8, ls="--")
        axes[0, j].set_title(f"{panel} = {key}")
        axes[1, j].set_xlabel("Batches im neuen Prozess")
        for ax in axes[:, j]:
            ax.grid(alpha=0.25)
    axes[0, 0].set_ylabel("Abdeckung 80 %-Intervall (CV+)")
    axes[1, 0].set_ylabel("Intervallbreite / Std.")
    axes[0, 0].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
