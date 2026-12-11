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
    .pip_install("tabicl", "scikit-learn", "pandas", "matplotlib", "xlrd", "catboost", "scipy", "fastapi[standard]")
    .run_commands(
        'python -c "from huggingface_hub import hf_hub_download as h; '
        "h('jingang/TabICL', 'tabicl-regressor-v2-20260212.ckpt')\""
    )
    .add_local_python_source("ramp_transfer")
    .add_local_file("scripts/run_v3.py", remote_path="/root/run_v3.py")
    .add_local_file("scripts/run_v4.py", remote_path="/root/run_v4.py")
    .add_local_file("scripts/run_v5.py", remote_path="/root/run_v5.py")
    .add_local_file("scripts/run_v6.py", remote_path="/root/run_v6.py")
    .add_local_file("scripts/run_v7.py", remote_path="/root/run_v7.py")
    .add_local_file("scripts/run_v8_warranty.py", remote_path="/root/run_v8_warranty.py")
)
if Path("data/raw/concrete").exists():
    image = image.add_local_dir("data/raw/concrete", remote_path="/data/raw/concrete")
if Path("data/raw/steelbench").exists():
    image = image.add_local_dir("data/raw/steelbench", remote_path="/data/raw/steelbench")
if Path("data/raw/pharma").exists():
    image = image.add_local_dir("data/raw/pharma", remote_path="/data/raw/pharma")
if Path("data/raw/sp2020").exists():
    image = image.add_local_dir("data/raw/sp2020", remote_path="/data/raw/sp2020")
app = modal.App("ramp-transfer", image=image)
vol = modal.Volume.from_name("ramp-transfer-results", create_if_missing=True)
progress = modal.Dict.from_name("ramp-transfer-progress", create_if_missing=True)  # live job status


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


@app.function(cpu=8, memory=8192, timeout=4 * 3600, volumes={"/results": vol})
def run_v8_job(job: str, quick: bool = False) -> str:
    from pathlib import Path

    import torch
    from run_v8_warranty import run_job as v8

    from ramp_transfer import warranty

    torch.set_num_threads(8)
    warranty.PATH = Path("/data/raw/sp2020/sp2020.csv")
    out = Path("/results/v8_quick" if quick else "/results/v8")
    vol.reload()
    path = v8(job, quick=quick, out=out)
    vol.commit()
    return str(path)


@app.local_entrypoint()
def v8(quick: bool = False) -> None:
    import sys

    sys.path.insert(0, "scripts")
    from run_v8_warranty import all_jobs

    jobs = all_jobs(quick=quick)
    list(run_v8_job.map(jobs, [quick] * len(jobs)))
    print("finished", len(jobs), "v8 jobs")


V7_OUT = Path("/results/v7")
vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm")
    .env({"HF_XET_HIGH_PERFORMANCE": "1", "HF_HOME": "/hf"})
)
hf_vol = modal.Volume.from_name("hf-cache", create_if_missing=True)
sandbox_image = modal.Image.debian_slim(python_version="3.12").pip_install("numpy", "pandas")


def sandbox_runner(code: str, frames: dict[str, str]) -> dict[str, str]:
    """Run LLM-written feature code in a network-less Modal Sandbox; only feature columns go in."""
    from ramp_transfer.agents import CODE_HARNESS

    sb_app = modal.App.lookup("ramp-transfer-sandbox", create_if_missing=True)
    sb = modal.Sandbox.create(app=sb_app, image=sandbox_image, block_network=True, timeout=180, cpu=1)
    try:
        sb.exec("mkdir", "-p", "/w").wait()
        files = {"code.py": code, "harness.py": CODE_HARNESS} | {f"{k}.csv": v for k, v in frames.items()}
        for name, text in files.items():
            with sb.open(f"/w/{name}", "w") as f:
                f.write(text)
        p = sb.exec("python", "/w/harness.py", "/w/code.py", "/w", timeout=120)
        p.wait()
        if p.returncode != 0:
            raise RuntimeError(p.stderr.read()[-500:])
        out = {}
        for k in frames:
            with sb.open(f"/w/{k}_out.csv", "r") as f:
                out[k] = f.read()
        return out
    finally:
        sb.terminate()


def _v7_paths() -> None:
    from ramp_transfer import pharma, steelbench

    steelbench.PATH = Path("/data/raw/steelbench/steelbench_core_open.csv")
    pharma.DIR = Path("/data/raw/pharma")


@app.cls(image=vllm_image, gpu="H100", volumes={"/hf": hf_vol}, timeout=3 * 3600, scaledown_window=900)
class LLMWorker:
    model: str = modal.parameter()

    @modal.enter()
    def load(self) -> None:
        import time

        from huggingface_hub import snapshot_download
        from vllm import LLM

        self.think = self.model.endswith(":think")
        name = self.model.removesuffix(":think")
        for attempt in range(6):  # HF drops connections now and then; load from local dir afterwards
            try:
                path = snapshot_download(name, ignore_patterns=["*.pth", "original/*"])
                break
            except Exception:
                if attempt == 5:
                    raise
                time.sleep(20 * (attempt + 1))
        hf_vol.commit()
        kw = {"max_model_len": 16384, "gpu_memory_utilization": 0.9}
        if "Mistral" in name:
            kw |= {"tokenizer_mode": "mistral", "config_format": "mistral", "load_format": "mistral"}
            kw |= {"limit_mm_per_prompt": {"image": 0}}
        self.llm = LLM(path, **kw)

    @modal.method()
    def chat(self, prompts: list[str], temperature: float = 0.6, max_tokens: int = 8192) -> list[str]:
        from vllm import SamplingParams

        sp = SamplingParams(temperature=temperature, max_tokens=max_tokens, seed=0)
        msgs = [[{"role": "user", "content": p}] for p in prompts]
        try:  # Qwen3 hybrid thinking: off by default, on for the ":think" variant
            outs = self.llm.chat(msgs, sp, chat_template_kwargs={"enable_thinking": self.think})
        except (TypeError, ValueError):
            outs = self.llm.chat(msgs, sp)
        return [o.outputs[0].text for o in outs]


@app.function(cpu=4, memory=8192, timeout=3600, volumes={"/results": vol})
def v7_prepare(dataset: str, family: str, seed: int) -> dict:
    _v7_paths()
    from run_v7 import prepare

    return prepare(dataset, family, seed)


@app.function(cpu=4, memory=8192, timeout=3600)
def v7_feedback(dataset: str, family: str, seed: int, answer: str) -> dict:
    _v7_paths()
    from run_v7 import a3_feedback

    return a3_feedback(dataset, family, seed, answer)


@app.function(cpu=8, memory=8192, timeout=4 * 3600, volumes={"/results": vol}, max_containers=40)
def v7_eval(task: tuple, model: str, answers: dict, r1: dict, quick: bool, out: Path) -> str:
    import torch

    torch.set_num_threads(8)
    _v7_paths()
    from run_v7 import evaluate_agent

    vol.reload()
    p = evaluate_agent(task, model, answers, r1, quick, out, runner=sandbox_runner)
    vol.commit()
    progress[f"{out.name}/{p.stem}"] = "done"
    return str(p)


@app.function(cpu=8, memory=8192, timeout=4 * 3600, volumes={"/results": vol}, max_containers=30)
def v7_baseline(dataset: str, family: str, seed: int, quick: bool, out: Path) -> str:
    import torch

    torch.set_num_threads(8)
    _v7_paths()
    from run_v7 import run_baselines

    vol.reload()
    p = run_baselines(dataset, family, seed, quick, out)
    vol.commit()
    progress[f"{out.name}/{p.stem}"] = "done"
    return str(p)


@app.function(cpu=8, memory=8192, timeout=4 * 3600, volumes={"/results": vol}, max_containers=20)
def v7_distill(dataset: str, family: str, quick: bool, out: Path) -> str:
    import torch

    torch.set_num_threads(8)
    _v7_paths()
    from run_v7 import run_distill

    vol.reload()
    p = run_distill(dataset, family, quick, out)
    vol.commit()
    progress[f"{out.name}/{p.stem}"] = "done"
    return str(p)


def _v7_cpu_map(fn, *iters):
    remote = {"prepare": v7_prepare, "a3_feedback": v7_feedback, "evaluate_agent": v7_eval}[fn.__name__]
    return remote.map(*iters)


@app.function(cpu=1, timeout=12 * 3600, volumes={"/results": vol})
def v7_model(model: str, tasks: list, quick: bool, out: Path) -> str:
    _v7_paths()
    from run_v7 import run_model

    small = ("Qwen3-8B", "phi-4")  # fit in 48 GB with KV cache
    gpu = "L40S" if any(s in model for s in small) else "H100"
    worker = LLMWorker.with_options(gpu=gpu)(model=model)
    progress[f"{out.name}/llm_{model}"] = f"running on {gpu}"
    run_model(model, tasks, lambda ps: worker.chat.remote(ps), quick, out, cpu_map=_v7_cpu_map)
    vol.commit()
    progress[f"{out.name}/llm_{model}"] = "done"
    return f"{model} done"


@app.function(cpu=1, timeout=20 * 3600, volumes={"/results": vol})
def v7_orchestrate(quick: bool = False, models: str = "") -> None:
    _v7_paths()
    from run_v7 import MODELS, all_tasks, distill_jobs

    out = Path("/results/v7_quick") if quick else V7_OUT
    tasks = [tuple(t) for t in all_tasks(quick)]
    chosen = [m for m in models.split(",") if m] or (MODELS[:1] if quick else MODELS)
    calls = [v7_baseline.spawn(*t, quick, out) for t in tasks]
    calls += [v7_distill.spawn(d, f, quick, out) for d, f in distill_jobs(quick)]
    calls += [v7_model.spawn(m, tasks, quick, out) for m in chosen]
    for c in calls:
        try:
            print(c.get(), flush=True)
        except Exception as e:  # one failing model must not kill the others
            print("FAILED:", repr(e)[:500], flush=True)


@app.local_entrypoint()
def v7(quick: bool = False, models: str = "") -> None:
    v7_orchestrate.remote(quick, models)


@app.local_entrypoint()
def status(prefix: str = "v7") -> None:
    items = sorted((k, v) for k, v in progress.items() if k.startswith(prefix))
    print("\n".join(f"{k}: {v}" for k, v in items) or "nothing yet")
    print(sum(v == "done" for _, v in items), "done")


# Demo API (scales to zero, costs nothing while idle): uv run modal deploy modal_app.py
@app.function(cpu=8, memory=8192, timeout=900, scaledown_window=120, max_containers=2)
@modal.asgi_app()
def predictor_api():
    import pandas as pd
    import torch
    from fastapi import FastAPI
    from pydantic import BaseModel

    from ramp_transfer.predictor import predict

    torch.set_num_threads(8)
    _v7_paths()
    api = FastAPI(title="ramp-transfer predictor")

    class Request(BaseModel):
        dataset: str = "pharma"
        batches: list[dict] = []
        query: list[dict]
        spec_min: float | None = None
        fast: bool = False
        exclude_family: str | None = None

    @api.post("/predict")
    def _predict(req: Request) -> dict:
        return predict(
            req.dataset, pd.DataFrame(req.batches), pd.DataFrame(req.query), req.spec_min, req.fast, req.exclude_family
        )

    return api


@app.local_entrypoint()
def main() -> None:
    calls = run_job.spawn_map(JOBS)
    print("spawned", len(JOBS), "jobs:", calls)
