# ramp-transfer

Work in progress.

When a plant starts a new product, there is no data for it yet, so the first batches are mostly trial and error. I'm looking at whether a tabular foundation model (TabICL) can predict the quality of a new product from a handful of batches if it also gets batches from related products as context.

## What I'm looking at
- Does history from related products reduce the error over the first 1–20 batches?
- When does it hurt, e.g. when the "related" products are not actually related?
- Can good neighbours be picked from metadata before the first batch exists?
- Are the prediction intervals reliable enough for a release decision?
- What does a pipeline around the model add compared to using the open-source model as is (all history in, raw features, raw quantiles)?

Data: [SteelBench v1.0](https://zenodo.org/records/18530558) (steel grades, literature data), [Žagar & Mihelič](https://doi.org/10.6084/m9.figshare.c.5645578) (pharma production, 1,005 batches) and UCI concrete. Raw files go to `data/raw/` and are not in the repo.

## What it looks like so far

![first batches and library size](results/figures/first_batches.png)

- Pharma: with history from other products the error after one batch is about 27 % lower than with the new product's batches alone. Using all history and the selected context give about the same result there.
- Steel: before the first heat, metallurgy features plus MMD-selected neighbours are about 24 % better than raw features with all history. After 3 batches the gap is small.
- More historical products help the cold start in both datasets (right). Steel is noisy literature data, so the absolute error stays high.

![abstention, intervals, release](results/figures/intervals_release.png)

- If only unrelated history is available, refusing it (abstention) is better than using it. When good and unrelated sources are mixed, abstention costs a bit of accuracy.
- Raw TabICL quantiles cover 75–77 % instead of 80 %. CV+ fixes that from about 5 batches on.
- As a release rule (lower bound ≥ spec) this lowers the out-of-spec batches released on pharma from 2.7 % to 0.7 % at n=5. On steel the difference is small.

Things that did not work: choosing the next batch by model uncertainty was not better than random. Physics features did nothing on pharma.

More numbers: `results/v4/summary.md`, CSVs in `results/v5/` and `results/v6/`.

## Next
- LLM agents on top (open models via vLLM on Modal): mapping a messy plant export onto the schema, spotting corrupted historical products, proposing features that are kept only if they help on held-out products. First small run done, larger run pending.
- Distilling the TabICL setup into a small CatBoost model for fast prediction. First numbers: same error as the teacher at ~50–70 ms per 1k rows instead of ~2 min.
- A clean dataset from a single plant with low measurement noise. SteelBench is too noisy for a real "batches saved" number.
- FirePFN as a second open model once regression weights are released. TabPFN is skipped (licence token).

## Run
```bash
uv sync
uv run python scripts/run_v6.py --quick       # CPU, a few minutes
uv run python scripts/run_v7.py --quick       # CPU, dummy LLM
uv run modal run --detach modal_app.py::v7    # full run on Modal
uv run python scripts/make_figures.py
uv run ruff check . && uv run pytest
```
Test batches never go into context, training, selection or calibration (`tests/`).

No LightGBM: its OpenMP runtime deadlocks next to PyTorch on macOS.
