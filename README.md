# ramp-transfer

Experiments with TabICL on small and shifted tabular datasets. Mostly checking when in-context transfer actually beats CatBoost or Gaussian processes, and when it doesn't.

## Notes by version

- v1-v6 (pharma, SteelBench, concrete): adding history from related products helps on the first few batches (~24-27% lower error). CV+ fixes interval coverage; abstention helps when unrelated sources are mixed in. See `results/v4/summary.md`.
- v8-v13 (sp2020, NHTSA, TudoBonus, SF 311, Backblaze, SCANIA): telemetry and object photos beat simple intake rules, complaint text and street photos don't. On big telemetry tables TabICL and CatBoost are basically tied.
- v14-v15 (DINOv2 + TabICL): on a toy 2D puck physics task, TabICL beats CatBoost and MLP at n=5-80 and transfers to new tables without retraining. On MVTec product photos, plain DINOv2 patch distances already hit 0.95 AUC from 4 normal photos and TabICL on top doesn't help.
- v16 (Bayesian optimization on Concrete, Yacht, Airfoil): EI over TabICL's predicted quantiles beats Gaussian processes on Concrete and Yacht, and transfers across unseen concrete families from 3 trials. See `results/v16/summary.md`.

![bayesian optimization](results/v16/bo_benchmark.png)

## Running things

```bash
uv sync
uv run python scripts/run_v6.py --quick
uv run python scripts/run_v14_world_model.py --quick
uv run python scripts/run_v15_patch_anomalies.py
uv run python scripts/run_v16_bo.py
uv run ruff check . && uv run pytest
```

Raw data goes in `data/raw/` (not checked in). Full tables and plots are in `results/v*/`.
LightGBM is skipped because its OpenMP runtime deadlocks next to PyTorch on macOS.
