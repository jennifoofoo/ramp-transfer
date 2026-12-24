# ramp-transfer

Experiments on where tabular foundation models (mostly TabICL) actually help when data is scarce or shifts to a new product/regime — and where they don't.

## Main takeaways

- **Manufacturing cold start (`v1`–`v6`, pharma, SteelBench, UCI concrete):** pulling in history from related products cuts early error by ~24–27 % over the first few batches; CV+ fixes under-covered intervals, and abstention helps when unrelated sources are mixed in. (`results/v4/summary.md`)
- **Service & warranty logs (`v8`–`v13`, sp2020, NHTSA, TudoBonus, SF 311, Backblaze, SCANIA):** telemetry (Backblaze +0.32 AUC, SCANIA +0.10) and object-state photos (TudoBonus +0.04 to +0.22) beat simple intake rules; complaint text (NHTSA, even with LLM extraction) and post-hoc street photos (SF 311) don't. On large clean telemetry tables, TabICL and CatBoost tie.
- **DINOv2 + TabICL (`v14`–`v15`):** on a toy 2D puck physics setup from images, TabICL beats CatBoost/MLP at n = 5–80 and transfers to unseen tables without retraining (`results/v14/summary.md`). On MVTec product photos, raw DINOv2 patch distance works on its own (0.95 AUC at 4 normal photos) and adding TabICL doesn't help (`results/v15/summary.md`).
- **Bayesian optimization (`v16`, Concrete, Yacht, Airfoil):** Expected Improvement over TabICL's predicted quantiles beats Gaussian processes on Concrete and Yacht and transfers across unseen concrete binder families from 3 trials (`results/v16/summary.md`).

![bayesian optimization](results/v16/bo_benchmark.png)

## Run

```bash
uv sync
uv run python scripts/run_v6.py --quick
uv run python scripts/run_v14_world_model.py --quick
uv run python scripts/run_v15_patch_anomalies.py
uv run python scripts/run_v16_bo.py
uv run ruff check . && uv run pytest
```

Raw datasets live in `data/raw/` (gitignored). Full tables and plots per experiment are in `results/v*/`.
No LightGBM because its OpenMP runtime deadlocks next to PyTorch on macOS.
