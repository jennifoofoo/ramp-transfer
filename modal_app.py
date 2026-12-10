"""Run the v2 experiment jobs on Modal; results persist in the Modal volume 'ramp-transfer-results'.

Smoke test:  uv run modal run modal_app.py::smoke
Full run:    uv run modal run --detach modal_app.py
Fetch:       uv run modal volume get ramp-transfer-results v2 results/
"""

from pathlib import Path

import modal

JOBS = [
    "synth:0.9",
    "synth:0.6",
    "synth:0.3",
    "synth:0.0",
    "synth:-0.6",
    "concrete:cement_only",
    "concrete:slag",
    "concrete:fly_ash",
    "concrete:slag_fly_ash",
]

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install("tabicl", "scikit-learn", "pandas", "matplotlib", "xlrd", "catboost", "scipy")
    .run_commands(
        'python -c "from huggingface_hub import hf_hub_download as h; '
        "h('jingang/TabICL', 'tabicl-regressor-v2-20260212.ckpt')\""
    )
    .add_local_python_source("ramp_transfer")
    .add_local_file("scripts/run_v3.py", remote_path="/root/run_v3.py")
    .add_local_file("scripts/run_v4.py", remote_path="/root/run_v4.py")
    .add_local_file("scripts/run_v5.py", remote_path="/root/run_v5.py")
    .add_local_file("scripts/run_v6.py", remote_path="/root/run_v6.py")
)
if Path("data/raw/concrete").exists():
    image = image.add_local_dir("data/raw/concrete", remote_path="/data/raw/concrete")
if Path("data/raw/steelbench").exists():
    image = image.add_local_dir("data/raw/steelbench", remote_path="/data/raw/steelbench")
if Path("data/raw/pharma").exists():
    image = image.add_local_dir("data/raw/pharma", remote_path="/data/raw/pharma")
app = modal.App("ramp-transfer", image=image)
vol = modal.Volume.from_name("ramp-transfer-results", create_if_missing=True)


@app.function(cpu=8, memory=8192, timeout=4 * 3600, volumes={"/results": vol})
def run_job(job: str, quick: bool = False) -> str:
    from pathlib import Path

    import pandas as pd
    import torch

    from ramp_transfer import concrete, synth
    from ramp_transfer.experiment import Config, learning_curve, split_target

    torch.set_num_threads(8)
    out = Path("/results/v2_quick" if quick else "/results/v2")
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{job.replace(':', '_')}.csv"
    vol.reload()
    if path.exists():
        return f"{job} already done"

    cfg = Config(n_list=[3, 10], reps=2, conformal_reps=1) if quick else Config(reps=20, conformal_reps=5)
    kind, arg = job.split(":")
    if kind == "synth":
        fam = synth.make_family(float(arg), seed=cfg.seed)
        test_idx, _ = split_target(fam.target, cfg.n_test, cfg.seed)
        rows = learning_curve(fam.source, fam.target, synth.FEATURES, cfg, {"rho": float(arg)}, test_idx)
    else:
        src, tgt = concrete.split_family(concrete.load_concrete(), arg)
        test_idx, _ = split_target(tgt, 100, cfg.seed)
        rows = learning_curve(src, tgt, concrete.FEATURES, cfg, {"target": arg}, test_idx)
    pd.DataFrame(rows).to_csv(path, index=False)
    vol.commit()
    return f"{job} saved"


@app.function(cpu=8, memory=8192, timeout=4 * 3600, volumes={"/results": vol})
def run_v3_job(job: str) -> str:
    from pathlib import Path

    import torch
    from run_v3 import run_job as v3

    from ramp_transfer.models import METHODS

    torch.set_num_threads(8)
    vol.reload()
    path = v3(job, [m for m in METHODS if m != "gbm_target"], out=Path("/results/v3"))
    vol.commit()
    return str(path)


@app.local_entrypoint()
def v3() -> None:
    from ramp_transfer.concrete import FAMILIES

    jobs = [f"{f}:{s}" for f in FAMILIES for s in range(5)]
    run_v3_job.spawn_map(jobs)
    print("spawned", len(jobs), "v3 jobs")


@app.function()
def smoke() -> None:
    print(run_job.remote("synth:0.0", quick=True))
    print(run_job.remote("concrete:slag", quick=True))


@app.function(cpu=8, memory=8192, timeout=4 * 3600, volumes={"/results": vol})
def run_v4_job(job: str, quick: bool = False) -> str:
    from pathlib import Path

    import torch
    from run_v4 import run_job as v4

    from ramp_transfer import steelbench

    torch.set_num_threads(8)
    steelbench.PATH = Path("/data/raw/steelbench/steelbench_core_open.csv")
    out = Path("/results/v4_quick" if quick else "/results/v4")
    vol.reload()
    path = v4(job, quick=quick, out=out)
    vol.commit()
    return str(path)


@app.local_entrypoint()
def v4(quick: bool = False) -> None:
    import sys

    sys.path.insert(0, "scripts")
    from run_v4 import all_jobs

    jobs = all_jobs(quick=quick)
    list(run_v4_job.map(jobs, [quick] * len(jobs)))
    print("finished", len(jobs), "v4 jobs")


@app.function(cpu=8, memory=8192, timeout=4 * 3600, volumes={"/results": vol})
def run_v5_job(job: str, quick: bool = False) -> str:
    from pathlib import Path

    import torch
    from run_v5 import run_job as v5

    from ramp_transfer import concrete, pharma, steelbench

    torch.set_num_threads(8)
    concrete.PATH = Path("/data/raw/concrete/Concrete_Data.xls")
    steelbench.PATH = Path("/data/raw/steelbench/steelbench_core_open.csv")
    pharma.DIR = Path("/data/raw/pharma")
    out = Path("/results/v5_quick" if quick else "/results/v5")
    vol.reload()
    path = v5(job, quick=quick, out=out)
    vol.commit()
    return str(path)


@app.local_entrypoint()
def v5(quick: bool = False) -> None:
    import sys

    sys.path.insert(0, "scripts")
    from run_v5 import all_jobs

    jobs = all_jobs(quick=quick)
    list(run_v5_job.map(jobs, [quick] * len(jobs)))
    print("finished", len(jobs), "v5 jobs")


@app.function(cpu=8, memory=8192, timeout=4 * 3600, volumes={"/results": vol})
def run_v6_job(job: str, quick: bool = False) -> str:
    from pathlib import Path

    import torch
    from run_v6 import run_job as v6

    from ramp_transfer import pharma, steelbench

    torch.set_num_threads(8)
    steelbench.PATH = Path("/data/raw/steelbench/steelbench_core_open.csv")
    pharma.DIR = Path("/data/raw/pharma")
    out = Path("/results/v6_quick" if quick else "/results/v6")
    vol.reload()
    path = v6(job, quick=quick, out=out)
    vol.commit()
    return str(path)


@app.local_entrypoint()
def v6(quick: bool = False) -> None:
    import sys

    sys.path.insert(0, "scripts")
    from run_v6 import all_jobs

    jobs = all_jobs(quick=quick)
    list(run_v6_job.map(jobs, [quick] * len(jobs)))
    print("finished", len(jobs), "v6 jobs")


@app.local_entrypoint()
def main() -> None:
    calls = run_job.spawn_map(JOBS)
    print("spawned", len(JOBS), "jobs:", calls)
