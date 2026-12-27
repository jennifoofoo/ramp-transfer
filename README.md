# ramp-transfer

I'm trying out when data from related products helps to predict a new one, mostly with TabICL on small public datasets. Some of it worked, some didn't, and I write down both.

## Notes by version

- v1-v6 (concrete, pharma, SteelBench): history from related products helps on the first few batches. Clearest on concrete, 35-70% lower error than without. On pharma the error is ~27% lower after one batch, but still only about as good as predicting the product's average, so the model may just pick up the usual level. Steel is noisy and not much better.
- v8-v13 (sp2020, NHTSA, TudoBonus, SF 311, Backblaze, SCANIA): telemetry and object photos beat simple rules, complaint text and street photos don't. TabICL and CatBoost are basically tied on the big telemetry tables.
- v14-v15 (DINOv2 + TabICL): on a toy 2D puck task TabICL beats CatBoost and MLP from n=10 on. Up to n=20 simply assuming that nothing moves is as good or better. On MVTec photos plain DINOv2 patch distances already get 0.95 AUC from 4 normal photos, TabICL on top doesn't help.
- v16 (Bayesian optimization): EI over TabICL's quantiles beats Gaussian processes on Concrete, is about even on Yacht and loses on Airfoil. With the other concrete families as context it needs fewer trials on a new one.

![bayesian optimization](results/v16/bo_benchmark.png)

## What didn't work

- Picking the next batch by model uncertainty was not really better than random.
- Physics features did nothing on pharma.
- Complaint text didn't help to predict recalls, no matter if TF-IDF, embeddings or LLM-extracted fields.

## Open questions

- How much of the gain is just knowing the average of a product?
- Neighbours are picked with features from the new product's training pool. Does it still work with only what is known before the first batch?
- Does any of this carry over between process steps?

## Running things

```bash
uv sync
uv run python scripts/run_v6.py --quick
uv run python scripts/run_v14_world_model.py --quick
uv run python scripts/run_v15_patch_anomalies.py
uv run python scripts/run_v16_bo.py
uv run ruff check . && uv run pytest
```

Raw data goes in `data/raw/` (not checked in). Tables and plots are in `results/v*/`.
LightGBM is skipped because its OpenMP runtime deadlocks next to PyTorch on macOS.

Ideas taken from [CRUMB](https://arxiv.org/abs/2606.11473) (context selection by MMD), [Li 2026](https://arxiv.org/abs/2612.12150) (wrong rows in the context) and [Jackknife+](https://arxiv.org/abs/1905.02928) (CV+ intervals).
