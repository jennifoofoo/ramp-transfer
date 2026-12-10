"""v7: LLM agents around the TFM pipeline (A1 schema onboarding, A2 fault triage, A3 feature hypotheses)
plus distillation of the TabICL teacher into a CatBoost student.

Quick CPU run (stub LLM, no GPU):  uv run python scripts/run_v7.py --quick
Full run on Modal (open LLMs):     uv run modal run --detach modal_app.py::v7
Report + plots:                    uv run python scripts/run_v7.py --report
"""

from __future__ import annotations

import argparse
import glob
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ramp_transfer import agents, pharma, steelbench
from ramp_transfer.distill import distill
from ramp_transfer.features import add_pharma_physics, add_steel_physics
from ramp_transfer.models import fit_predict
from ramp_transfer.neighbors import rank_neighbors, select_neighbors, source_distance_quantile

OUT_DEFAULT = Path(__file__).resolve().parents[1] / "results" / "v7"
MODELS = ["Qwen/Qwen3-8B", "Qwen/Qwen3-32B", "openai/gpt-oss-20b", "microsoft/phi-4"]
# more expensive extras, run later via --models
EXTRA_MODELS = ["Qwen/Qwen3-32B:think", "mistralai/Mistral-Small-3.2-24B-Instruct-2506"]
FAULT_LEVELS = [1, 2, 4]  # corrupted source groups, cycled over seeds
N_SEEDS = 3


def n_faulty(seed: int) -> int:
    return FAULT_LEVELS[seed % len(FAULT_LEVELS)]


def slug(model: str) -> str:
    return model.split("/")[-1].replace(":", "-")


def _load(dataset: str):
    if dataset == "pharma":
        return pharma.load_pharma(), list(pharma.FEATURES), pharma.split_family, pharma.grouped_test_idx
    return steelbench.load_steelbench(), list(steelbench.FEATURES), steelbench.split_family, steelbench.grouped_test_idx


def _split(dataset: str, family: str, seed: int):
    df, feats, split_fn, test_fn = _load(dataset)
    src, tgt = split_fn(df, family)
    te_idx = test_fn(tgt, frac=0.3, seed=seed)
    pool_idx = np.setdiff1d(np.arange(len(tgt)), te_idx)
    return src, tgt, feats, te_idx, pool_idx


def _eval(ctx, tgt, te_idx, pool_idx, feats, n_list, seed, tag, method="tabicl_transfer", reps=2) -> list[dict]:
    """Target batches come from the pool only; test rows are never in context or training."""
    test = tgt.iloc[te_idx].reset_index(drop=True)
    y_te = test["y"].to_numpy(float)
    scale = float(y_te.std()) or 1.0
    rows = []
    for n in n_list:
        for rep in range(reps if n > 0 else 1):
            rng = np.random.default_rng(1000 * seed + rep)
            idx = rng.choice(pool_idx, min(n, len(pool_idx)), replace=False) if n else []
            train = tgt.iloc[idx].reset_index(drop=True)
            mu = fit_predict(method, ctx, train, test, feats)[0]
            rmse = float(np.sqrt(np.mean((mu - y_te) ** 2)))
            rows.append({**tag, "n": n, "rep": rep, "rmse_raw": rmse, "rmse_norm": rmse / scale})
    return rows


def stub_llm(prompts: list[str]) -> list[str]:
    # CPU stand-in for --quick: valid but uninformed answers exercise parsing + evaluation
    code = "```python\ndef make_features(df):\n    return df.rank(pct=True).add_suffix('_rank')\n```"
    return [
        code if "make_features" in p else "{}" if "onboard" in p else '{"drop": []}' if "curate" in p else "[]"
        for p in prompts
    ]


# ---------- stage 0: prompts (model independent) ----------


def prepare(dataset: str, family: str, seed: int) -> dict:
    src, tgt, feats, te_idx, pool_idx = _split(dataset, family, seed)
    pool_x = tgt.iloc[pool_idx][feats + ["process"]]  # unlabeled target features only
    foreign, truth = agents.scramble_schema(tgt[feats], feats, seed)
    bad_src, faults = agents.inject_faults(src, dataset, n_faulty(seed), seed)
    diag = agents.diagnostics(bad_src, pool_x, feats)
    return {
        "task": (dataset, family, seed),
        "a1": agents.schema_prompt(dataset, src, foreign.iloc[pool_idx], feats),
        "a2": agents.triage_prompt(dataset, diag),
        "a3": agents.feature_prompt(dataset, src, feats),
        "a4": agents.code_prompt(dataset, src, feats),
        "a1_truth": truth,
        "a2_truth": faults,
        "a2_rule": agents.rule_triage(diag),
    }


# ---------- stage 1: model-independent baselines ----------


def run_baselines(dataset: str, family: str, seed: int, quick: bool, out: Path) -> Path:
    path = out / f"baseline_{dataset}_{family}_{seed}.csv"
    if path.exists():
        return path
    prep = prepare(dataset, family, seed)
    src, tgt, feats, te_idx, pool_idx = _split(dataset, family, seed)
    n_list = [0, 3] if quick else [0, 3, 5]
    rows = []
    # A1: oracle schema vs string-similarity mapping
    foreign, truth = agents.scramble_schema(tgt[feats], feats, seed)
    naive = agents.naive_mapping(foreign, feats)
    for name, mapping in [
        ("oracle", {a: {"feature": f, "conversion": c} for a, (f, c) in truth.items()}),
        ("naive", naive),
    ]:
        acc_f, acc_full = agents.mapping_accuracy(mapping, truth)
        tgt_m = agents.apply_mapping(foreign, mapping, feats).join(tgt[["y", "process", "family"]])
        tag = {"exp": "a1", "dataset": dataset, "target": family, "seed": seed, "system": name}
        rows += [
            r | {"acc_feature": acc_f, "acc_full": acc_full}
            for r in _eval(src, tgt_m, te_idx, pool_idx, feats, n_list, seed, tag)
        ]
    # A2: contaminated sources with different cleaning strategies
    bad_src, faults = agents.inject_faults(src, dataset, n_faulty(seed), seed)
    pool_x = tgt.iloc[pool_idx]
    thr = source_distance_quantile(bad_src, feats, metric="mmd", q=0.75)
    ranking = rank_neighbors(bad_src, pool_x, feats, metric="mmd")
    ctxs = {
        "clean": (src, []),
        "no_cleaning": (bad_src, []),
        "mmd_abstain": (select_neighbors(bad_src, ranking, k=len(ranking), max_dist=thr), None),
        "rule": (bad_src[~bad_src["process"].isin(prep["a2_rule"])], prep["a2_rule"]),
        "oracle": (bad_src[~bad_src["process"].isin(list(faults))], list(faults)),
    }
    for name, (ctx, drop) in ctxs.items():
        if drop is None:
            drop = sorted(set(bad_src["process"]) - set(ctx["process"]))
        sc = agents.triage_scores(drop, faults) | {"n_faulty": len(faults)}
        tag = {"exp": "a2", "dataset": dataset, "target": family, "seed": seed, "system": name}
        rows += [r | sc for r in _eval(ctx, tgt, te_idx, pool_idx, feats, n_list, seed, tag)]
    # A3: raw vs hand-made physics features
    add = add_pharma_physics if dataset == "pharma" else add_steel_physics
    src_p, extra = add(src)
    tgt_p, _ = add(tgt)
    for name, (s, t, f) in {"raw": (src, tgt, feats), "physics": (src_p, tgt_p, feats + extra)}.items():
        tag = {"exp": "a3", "dataset": dataset, "target": family, "seed": seed, "system": name}
        rows += [r | {"lofo_rmse": agents.lofo_rmse(s, f)} for r in _eval(s, t, te_idx, pool_idx, f, n_list, seed, tag)]
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


# ---------- stage 2: A3 feedback round ----------


def a3_feedback(dataset: str, family: str, seed: int, answer: str) -> dict:
    src, *_ = _split(dataset, family, seed)
    _, feats, *_ = _load(dataset)
    valid, base = agents.score_proposals(src, feats, agents.parse_json(answer) or [], prefix="r1")
    fb = agents.feedback_text(valid, base)
    return {"valid": valid, "base": base, "prompt": agents.feature_prompt(dataset, src, feats, feedback=fb)}


# ---------- stage 3: evaluate one model's answers ----------


def evaluate_agent(task: tuple, model: str, answers: dict, r1: dict, quick: bool, out: Path, runner=None) -> Path:
    dataset, family, seed = task
    path = out / f"agent_{slug(model)}_{dataset}_{family}_{seed}.csv"
    if path.exists():
        return path
    src, tgt, feats, te_idx, pool_idx = _split(dataset, family, seed)
    n_list = [0, 3] if quick else [0, 3, 5]
    base_tag = {"dataset": dataset, "target": family, "seed": seed, "system": "agent", "model": slug(model)}
    rows = []
    # A1
    foreign, truth = agents.scramble_schema(tgt[feats], feats, seed)
    mapping = agents.parse_json(answers["a1"])
    mapping = mapping if isinstance(mapping, dict) else {}
    acc_f, acc_full = agents.mapping_accuracy(mapping, truth)
    tgt_m = agents.apply_mapping(foreign, mapping, feats).join(tgt[["y", "process", "family"]])
    rows += [
        r | {"acc_feature": acc_f, "acc_full": acc_full, "parsed": bool(mapping)}
        for r in _eval(src, tgt_m, te_idx, pool_idx, feats, n_list, seed, base_tag | {"exp": "a1"})
    ]
    # A2
    bad_src, faults = agents.inject_faults(src, dataset, n_faulty(seed), seed)
    dec = agents.parse_json(answers["a2"])
    drop = [int(g) for g in (dec.get("drop", []) if isinstance(dec, dict) else []) if str(g).lstrip("-").isdigit()]
    sc = agents.triage_scores(drop, faults) | {"n_faulty": len(faults)}
    ctx = bad_src[~bad_src["process"].isin(drop)]
    rows += [
        r | sc | {"parsed": isinstance(dec, dict)}
        for r in _eval(ctx, tgt, te_idx, pool_idx, feats, n_list, seed, base_tag | {"exp": "a2"})
    ]
    # A3: selection uses source-only LOFO scores of both rounds; target is touched only for the final test
    valid2, base = agents.score_proposals(src, feats, agents.parse_json(answers["a3r2"]) or [], prefix="r2")
    chosen = agents.select_features(r1["valid"] + valid2, base)
    src_a, cols = agents.apply_features(src, chosen, feats)
    tgt_a, _ = agents.apply_features(tgt, chosen, feats)
    lofo = agents.lofo_rmse(src_a, feats + cols) if cols else base
    extra = {"n_valid": len(r1["valid"]) + len(valid2), "n_kept": len(cols), "lofo_rmse": lofo}
    extra["kept"] = json.dumps([c["expr"] for c in chosen])
    rows += [
        r | extra for r in _eval(src_a, tgt_a, te_idx, pool_idx, feats + cols, n_list, seed, base_tag | {"exp": "a3"})
    ]
    # A4: free-form code in a sandbox; same source-only LOFO selection
    code = agents.extract_code(answers.get("a4", ""))
    src_c, tgt_c, cand = agents.code_features(code, src, tgt, feats, runner=runner or agents.local_runner)
    scored = [{"col": c, "expr": c, "lofo_rmse": agents.lofo_rmse(src_c, feats + [c])} for c in cand]
    kept = [v["col"] for v in agents.select_features(scored, base)]
    extra = {"n_valid": len(cand), "n_kept": len(kept), "lofo_rmse": agents.lofo_rmse(src_c, feats + kept)}
    rows += [
        r | extra for r in _eval(src_c, tgt_c, te_idx, pool_idx, feats + kept, n_list, seed, base_tag | {"exp": "a4"})
    ]
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def run_model(model: str, tasks: list[tuple], llm, quick: bool, out: Path, cpu_map=map) -> None:
    """One model end to end: round-1 prompts -> A3 feedback -> round-2 prompts -> evaluation."""
    preps = list(cpu_map(prepare, *zip(*tasks, strict=True)))
    seeds_out = {}
    keys = ("a1", "a2", "a3", "a4")
    r1 = llm([p[k] for p in preps for k in keys])
    for i, p in enumerate(preps):
        ans = dict(zip(keys, r1[len(keys) * i : len(keys) * (i + 1)], strict=True))
        seeds_out[tuple(p["task"])] = ans | {"a3r1": ans.pop("a3")}
    fbs = list(cpu_map(a3_feedback, *zip(*[(*t, seeds_out[t]["a3r1"]) for t in tasks], strict=True)))
    r2 = llm([f["prompt"] for f in fbs])
    for t, ans in zip(tasks, r2, strict=True):
        seeds_out[t]["a3r2"] = ans
    out.mkdir(parents=True, exist_ok=True)
    (out / f"answers_{slug(model)}.json").write_text(
        json.dumps({"|".join(map(str, t)): v for t, v in seeds_out.items()})
    )
    n = len(tasks)
    list(cpu_map(evaluate_agent, tasks, [model] * n, [seeds_out[t] for t in tasks], fbs, [quick] * n, [out] * n))


# ---------- distillation ----------


def run_distill(dataset: str, family: str, quick: bool, out: Path) -> Path:
    path = out / f"distill_{dataset}_{family}.csv"
    if path.exists():
        return path
    rows = []
    for seed in range(1 if quick else 2):
        src, tgt, feats, te_idx, pool_idx = _split(dataset, family, seed)
        test = tgt.iloc[te_idx].reset_index(drop=True)
        y_te = test["y"].to_numpy(float)
        scale = float(y_te.std()) or 1.0
        for n in [0, 3] if quick else [0, 1, 3, 5, 10, 20]:
            for rep in range(1 if quick else 2):
                rng = np.random.default_rng(1000 * seed + rep)
                idx = rng.choice(pool_idx, n, replace=False) if n else []
                train = tgt.iloc[idx].reset_index(drop=True)
                rest = np.setdiff1d(pool_idx, idx)
                pool_x = tgt.iloc[rest][feats + ["process"]].reset_index(drop=True)
                res = distill(src, train, pool_x, test, feats, n_aug=300 if quick else 1000, seed=rep)
                preds = {"teacher_tabicl": res["mu_teacher"], "student_catboost": res["mu_student"]}
                for m in ("catboost_pooled", "catboost_weighted"):
                    preds[m] = fit_predict(m, src, train, test, feats)[0]
                for m, mu in preds.items():
                    rmse = float(np.sqrt(np.mean((mu - y_te) ** 2)))
                    rows.append(
                        {
                            "dataset": dataset,
                            "target": family,
                            "seed": seed,
                            "rep": rep,
                            "n": n,
                            "system": m,
                            "rmse_norm": rmse / scale,
                            "agree_teacher": float(np.sqrt(np.mean((mu - res["mu_teacher"]) ** 2)) / scale),
                            "teacher_ms_per_1k": res["teacher_ms_per_1k"],
                            "student_ms_per_1k": res["student_ms_per_1k"],
                            "student_kb": res["student_kb"],
                        }
                    )
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def all_tasks(quick: bool = False) -> list[tuple]:
    p_f = pharma.target_families(pharma.load_pharma())
    s_f = steelbench.target_families(steelbench.load_steelbench())
    if quick:
        return [("pharma", p_f[0], 0), ("steel", s_f[0], 0)]
    return [(d, f, s) for d, fams in (("pharma", p_f), ("steel", s_f)) for f in fams for s in range(N_SEEDS)]


def distill_jobs(quick: bool = False) -> list[tuple]:
    return sorted({(d, f) for d, f, _ in all_tasks(quick)})


# ---------- report ----------


def _cat(out: Path, pattern: str) -> pd.DataFrame | None:
    files = sorted(glob.glob(str(out / pattern)))
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True) if files else None


def report(out: Path = OUT_DEFAULT) -> None:
    base, ag = _cat(out, "baseline_*.csv"), _cat(out, "agent_*.csv")
    if base is not None:
        base["model"] = "-"
        df = pd.concat([base, ag], ignore_index=True) if ag is not None else base
        df["system_model"] = np.where(df["model"] == "-", df["system"], df["model"].astype(str))
        agg = {"rmse_norm": ("rmse_norm", "mean")}
        for col in ("acc_feature", "acc_full", "precision", "recall", "f1", "lofo_rmse", "n_kept"):
            if col in df:
                agg[col] = (col, "mean")
        tab = df.groupby(["exp", "dataset", "system_model", "n"]).agg(**agg).reset_index()
        tab.to_csv(out / "summary_agents.csv", index=False)
        titles = {"a1": "A1 schema (n=0)", "a2": "A2 fault triage (n=0)", "a3": "A3 formulas (n=3)"}
        titles["a4"] = "A4 sandbox code (n=3)"
        fig, axes = plt.subplots(1, 4, figsize=(20, 4.2))
        for ax, exp in zip(axes, titles, strict=True):
            n_show = 0 if exp in ("a1", "a2") else 3
            is_base = (tab["exp"] == "a3") & tab["system_model"].isin(["raw", "physics"])
            sub = tab[(tab["n"] == n_show) & ((tab["exp"] == exp) | (is_base if exp == "a4" else False))]
            piv = sub.pivot_table(index="system_model", columns="dataset", values="rmse_norm")
            if piv.empty:
                continue
            piv.sort_values(piv.columns[0]).plot.barh(ax=ax)
            ax.set_title(titles[exp])
            ax.set_xlabel("Normalized RMSE")
            ax.grid(axis="x", alpha=0.3)
        fig.tight_layout()
        fig.savefig(out / "agents.png", dpi=150)
        plt.close(fig)
    dist = _cat(out, "distill_*.csv")
    if dist is not None:
        tab = (
            dist.groupby(["dataset", "system", "n"])
            .agg(rmse_norm=("rmse_norm", "mean"), agree_teacher=("agree_teacher", "mean"))
            .reset_index()
        )
        lat = dist.groupby("dataset")[["teacher_ms_per_1k", "student_ms_per_1k", "student_kb"]].median()
        tab.to_csv(out / "summary_distill.csv", index=False)
        lat.to_csv(out / "summary_distill_latency.csv")
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
        for ax, ds in zip(axes, ["pharma", "steel"], strict=True):
            for m, g in tab[tab["dataset"] == ds].groupby("system"):
                ax.plot(g["n"], g["rmse_norm"], marker="o", label=m)
            ax.set_title(f"{ds}: distillation")
            ax.set_xlabel("Target batches n")
            ax.set_ylabel("Normalized RMSE")
            ax.legend(fontsize=8)
            ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out / "distill.png", dpi=150)
        plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    args = ap.parse_args()
    if args.report:
        report(args.out)
        return
    out = args.out.parent / "v7_quick" if args.quick else args.out
    t0 = time.time()
    tasks = all_tasks(args.quick)
    for t in tasks:
        run_baselines(*t, args.quick, out)
    for d, f in distill_jobs(args.quick):
        run_distill(d, f, args.quick, out)
    run_model("stub/stub", tasks, stub_llm, args.quick, out)
    report(out)
    print(f"v7 done in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
