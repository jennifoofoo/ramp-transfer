# ramp-transfer

When a plant starts a new product or material, there is no history yet. The first batches are trial and error, and quality models only become useful after dozens of runs.

This repo tests whether that can be shortened: can a tabular foundation model (TabICL, TabPFN) predict the quality of a **new product or process from very few batches** if it gets batches from **related products or process steps** as context?

## Questions
1. Does context from related products cut the error for the first 1 to 20 batches, with honest uncertainty intervals?
2. When does transfer hurt, i.e. how similar do the neighbors have to be?
3. Can we tell which neighbors to trust **before the first batch**, from metadata only? (v4)
4. If the model picks the next trial batch itself, how many trial batches does that save? (v4)

## Status
- **v1/v2:** synthetic process families with a similarity knob plus real data (UCI concrete, NMC622 calendering). Summary in `results/v2/summary.md`.
- **v3:** robustness check on concrete with bootstrap CIs and TabPFN as second model. Summary in `results/v3/summary.md`.
- Short version: related data is the lever, the model is a small extra. With 1 to 5 batches the error drops by 35 to 70 % against the best model without prior data. Unrelated neighbors make it worse, and that does not show in the first batches.
- **v4 (next):** neighbor selection before batch 1 and choosing the first batches. Spec in `docs/specs/v4-nachbarwahl-und-erste-batches.md`, dataset candidates in `docs/datasets-next.md`.

## Methods compared
- A: gradient boosting, target batches only
- B: Gaussian process, target batches only
- C: TabICL, target batches only
- D: TabICL with neighbor batches in context (+ process one-hot)
- E: gradient boosting on pooled neighbor + target batches
- F, G, H (v2+): correction model, multi-task GP, gated transfer

Intervals: 80 % CV+ (conformal) for every method, plus native TabICL quantiles and GP intervals.

## Run
```bash
uv sync
uv run python scripts/run_synth.py --quick   # smoke run, ~1 min
uv run modal run --detach modal_app.py       # v2 jobs on Modal, results in volume ramp-transfer-results
```
Real data goes to `data/raw/` and is not part of the repo.

## Check
```bash
uv run ruff check . && uv run pytest
```

## Notes
- TabICL weights (`jingang/TabICL`, BSD-3, ~114 MB) download from Hugging Face on first use.
- TabPFN needs a licence token and only runs locally.
- No LightGBM: on macOS its OpenMP runtime deadlocks next to PyTorch. Use sklearn's `HistGradientBoostingRegressor`.
