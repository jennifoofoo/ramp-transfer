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

### Repair log: new device types (sp2020)

Same question on service data: a home-appliance repair log ([sp2020](https://zenodo.org/records/3928487), 23.9k cases, 64 device types). Each device type is held out in turn. The context only holds cases that were finished before the prediction, features only come from what is known when the device arrives, and the claims of the new type come in time order.

![sp2020 cold start](results/v8/e1_cold_start.png)

- Spare part needed (`StockEntry`): the servicepoint alone gives AUC 0.97. Without it the models drop to 0.74–0.77, and within a servicepoint they are at chance. The earlier 0.97 was the servicepoint, not transfer.
- 5-day SLA miss: TabICL with other device types' history reaches 0.77 at claim 0, +0.04 over the servicepoint rate and +0.025 over pooled CatBoost (95 % CI over 18 types). The gap to CatBoost is gone after ~50 claims.
- Cost estimate, NFF proxy (no part, no estimate) and customer status requests: 0.63–0.79, cost estimate at 0.72 also within a servicepoint. CatBoost and TabICL are about the same.
- Cycle time intervals: raw TabICL quantiles cover 86–90 % for a nominal 80 %; CQR on the most recent window over-covers (97 %) with ~50-day wide intervals.
- Traffic light (auto-decide when the calibrated error bound is ≤ 5 %): the cut chosen on an earlier window does not hold later. Pooled rules reach 4–6 % error on parts, a per-servicepoint cut keeps it below 1 % at ~30 % automation. For the SLA almost nothing can be automated, which is the right answer here.

Label permutation gives AUC ~0.5 and no test feature vector appears in the context. Tables: `results/v8/summary.md`.

Traffic light under drift (E6): the cut is moved as delayed labels come in (ACI-style). On parts with servicepoint, TabICL devices above 5 % error in the later half of the test window drop from 9 to 2 of 23 (worst device 44 % → 10 %) at about the same automation. Without signal (parts without servicepoint) it lowers automation but errors stay at 12–22 %.

### Vehicle complaints: new model years (NHTSA)

Public NHTSA complaints (2.3M) and recalls. Task: for a new model year, does a complaint come before a recall of that component within 365 days? Context only holds complaints whose label was known before the first test complaint, with or without the predecessor years of the same model line; text is TF-IDF + SVD with the word "recall" masked. 21 held-out model years: nothing beats the component base rate (AUC 0.68 mean). Text, predecessor years and TabICL vs CatBoost all within ±0.02 with CIs around 0. Tables: `results/v9/summary.md`. With bge-small sentence embeddings instead of TF-IDF the text still adds nothing (−0.013, CI −0.036 to 0.010; `results/v9_emb/summary.md`). With LLM-extracted fields instead (Qwen2.5-7B-Instruct-AWQ on a T4 via vLLM, JSON-constrained: component, failure mode, severity 0–3, 12 flags such as repeat failure or dealer could not fix, repair attempts; all 85,472 texts, 1 unparseable) the text still does not beat the component rule: CatBoost + LLM fields vs rule −0.012 (CI −0.067 to 0.044), TabICL −0.033 (CI −0.108 to 0.044), LLM fields on top of the structured features −0.017 to −0.022, CIs around 0. A rule on the LLM component instead of NHTSA's coded component falls to 0.48 (−0.20). The LLM component agrees with NHTSA's coding for roughly 70–80 % of the large groups (`results/v9_llm/summary.md`, `scripts/llm_extract_nhtsa.py`).

### Refurbished appliances: do photos beat intake rules? (TudoBonus)

Public [TudoBonus](https://huggingface.co/datasets/TudoBonus/tudobonus) sample (CC BY 4.0): 2,160 returned household appliances with 4–6 photos each, catalogue metadata and the remanufacturing grade; 23k graded units in total. Post-inspection fields (defect boxes, AI photo captions, view tags) are dropped. Photos enter as the mean of frozen DINOv2-small embeddings, PCA fitted on the training fold. Rule = smoothed grade rate per SKU from all earlier graded units (backed off to type + brand). Splits: last 30 % by date, and 5-fold over SKU (unseen products).
- Photos beat the rule by +0.04 to +0.22 AUC and the best metadata model by +0.02 to +0.16, CIs above 0 except one (lowest grade, time split). Best: TabICL on metadata + photos, 0.82 (top grade) and 0.79 (lowest grade) on unseen SKUs.
- Inside a product type the rule is at chance (0.46–0.53), photos reach 0.66–0.74. The photo count alone gives 0.53–0.55.
- Caveat: the photos are taken at grading, not by a customer at intake. This shows that photos carry unit condition, not yet that field photos do. Tables: `results/v10/summary.md`.

### Street cleaning requests: do reporter photos predict a wasted trip? (SF 311)

Public [SF 311](https://data.sf.gov/City-Infrastructure/311-Cases/vw6y-z8j6) street and sidewalk cleaning requests from 2025 (public domain): 112k with a crew outcome, 10k with the reporter's photo downloaded. Target: the crew closed it as "No Work Needed" / "Unable to Locate" (54 %) instead of "Resolved". Intake fields: category, location, time, earlier requests on the same street. Same methods as v10; splits: last 30 % by date (14-day gap) and 5-fold over neighbourhood.
- The photo adds nothing: photo alone 0.52, photo on top of the intake fields −0.009 to +0.006 with CIs around 0. Intake fields beat the category rule (0.70 vs 0.64 on time, 0.66 vs 0.55 on new areas).
- Together with v10: photos help when the label is the state of the object in the photo (appliance grade), not when it depends on what happens after the report (the garbage is gone when the crew arrives).

### Hard drives: does telemetry beat a maker/capacity/age rule on a new model? (Backblaze)

Public [Backblaze Drive Stats](https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data) 2023–2024: 6.5M drive-month snapshots (first day of each month), 9k failures. Target: the drive fails within 30 days. Leave-one-model-out over the 20 models with the most 2024 failures: context = all other models in 2023, test = the held-out model in 2024 (all failures + 20k random others). Rule = smoothed failure rate per age bin, maker and capacity, with drive-months as the denominator. Telemetry = 13 SMART counters (log), 6 normalised values, 30-day deltas and non-zero flags of the error counters.
- Telemetry wins on every held-out model: rule 0.50 median AUC, metadata model 0.55, metadata + telemetry 0.87 (+0.32, CI 0.27–0.36; per-model CI above 0 in 20/20). TabICL = CatBoost (−0.003).
- Inside one model, the rule can only rank drives by age; that is why it is near chance. The rule still gives the fleet failure rate per model, telemetry tells which drive. Tables: `results/v13/summary.md`.

### Trucks: does telemetry beat a spec/age rule on unseen variants? (SCANIA Component X)

Public [SCANIA Component X](https://researchdata.se/en/catalogue/dataset/2024-34/3) (CC BY 4.0, Scania CV AB): 23,550 trucks with anonymised operational counters/histograms, 8 production specs and workshop-verified repairs of one anonymised component. One random evaluation time per truck (as in Scania's own validation protocol); target: repair within the next 48 (or 24) time steps; healthy trucks with shorter follow-up are dropped. Split: 5-fold over the full spec tuple, so every test truck has a configuration never seen in training. Rule = smoothed repair rate per age bin and `Spec_0`.
- H=48 (3.4 % positive): rule 0.70, spec + age model 0.76, spec + telemetry 0.81 (CatBoost) / 0.81 (TabICL). Telemetry vs rule +0.10 (CI 0.09–0.12), telemetry on top of the spec model +0.05 to +0.07. H=24 is similar (+0.08 vs rule).
- Telemetry alone (0.81) is as good as telemetry + spec: on unseen variants the specs add nothing once the counters are there. TabICL vs CatBoost +0.005 to +0.010, CIs around 0. Tables: `results/v12/summary.md`.

### Few-shot tabletop physics from images (v14, quick run)

Synthetic 2D puck arena (puck, central bumper, goal ring) rendered to 224×224 frames across 6 physics regimes (varying friction, mass, restitution, tilt). Frames enter as frozen DINOv2-small 2×2 quadrant-pooled patch features (PCA fit on training context) plus the push impulse; no ground-truth coordinates are given as input.
- Few-shot 1-step dynamics (n = 10 to 80 transitions): TabICL reaches 0.107 mean position error at n = 80 vs GP 0.119, Ridge 0.151, CatBoost 0.183, MLP 0.251 (persistence 0.197).
- Physics-shift transfer (4 source regimes in context → unseen regime, no retraining): TabICL transfer wins at every step (n = 5: 0.127 vs CatBoost pooled 0.154, TabICL target-only 0.332; n = 40: 0.100 vs CatBoost 0.141, MLP 0.210).
- Caveat: quick run on synthetic frames; in open-loop 5-step latent rollouts without transfer all models still drift (TabICL step-5 error 0.243). Tables: `results/v14/summary.md`.

### Visual defect detection on product photos (MVTec AD, v15)

Public MVTec AD subset (1,083 photos across 8 categories: bottle, cable, capsule, hazelnut, metal nut, pill, wood, zipper). Zero-shot anomaly detection given only `k_ref` intact reference photos and zero defect photos of the target category.
- Unsupervised DINOv2 16×16 patch cosine distances (top-5 patches) reach 0.951 mean ROC-AUC at `k_ref = 4` (bottle 1.000, metal nut 0.989, hazelnut 0.986) and 0.964 at `k_ref = 16`, beating global CLS pooling (0.838 at `k_ref = 4`).
- Cross-category transfer with TabICL (0.924) and CatBoost (0.908) does not beat the unsupervised patch distance: when the task is pure visual anomaly detection, DINOv2 patches alone are stronger and a tabular model on top adds nothing. Tables: `results/v15/summary.md`.

### Bayesian optimization: TabICL quantiles vs Gaussian processes (v16)

![bayesian optimization benchmark](results/v16/bo_benchmark.png)

Pool-based sequential optimization over three engineering datasets (UCI Concrete, 1,005 mixtures, 8D; UCI Yacht drag, 308 hulls, 6D; NASA Airfoil noise, 1,503 runs, 5D), 5 seeds each, starting from 5 random trials up to 30. TabICL computes non-parametric Expected Improvement directly over its 19 predicted quantiles (0.05–0.95); Gaussian Process uses a Matérn-5/2 ARD kernel with analytical EI; CatBoost uses a 5-model bootstrap ensemble. Metric: normalized simple regret (0.000 = global optimum in pool found).
- Concrete (n = 30): TabICL 0.000 (5/5 seeds found the exact optimum) vs CatBoost 0.048, GP 0.063, Random 0.138.
- Yacht (n = 30): TabICL 0.0000 (5/5 seeds) vs GP 0.0001, CatBoost 0.0005, Random 0.0018.
- Airfoil (n = 30): smooth low-dimensional physics favours GP (0.000) over TabICL (0.015), CatBoost (0.052) and Random (0.237).
- Concrete transfer BO (3 binder families in context → unseen family, 3 to 23 trials, 4 families × 5 seeds): TabICL transfer leads at every step (n = 5: 0.095 vs CatBoost transfer 0.129, TabICL scratch 0.203, GP 0.302; n = 23: 0.0027 vs CatBoost transfer 0.0096, GP 0.0333). Tables: `results/v16/summary.md`.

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
uv run python scripts/run_v8_warranty.py --quick  # sp2020, CPU
uv run python scripts/run_v9_nhtsa.py --quick     # NHTSA, needs data/raw/nhtsa
uv run python scripts/get_tudobonus.py && uv run python scripts/run_v10_tudobonus.py --embed && uv run python scripts/run_v10_tudobonus.py
uv run python scripts/get_sf311.py --meta --images 10000 && uv run python scripts/run_v11_sf311.py --embed && uv run python scripts/run_v11_sf311.py
uv run python scripts/get_backblaze.py && uv run python scripts/run_v13_backblaze.py   # needs the quarterly ZIPs in data/raw/backblaze
uv run python scripts/run_v12_scania.py       # needs SCANIA Component X CSVs in data/raw/scania
uv run python scripts/run_v14_world_model.py --quick  # DINOv2 + TabICL physics world model
uv run python scripts/run_v15_patch_anomalies.py      # MVTec AD DINOv2 patch anomalies
uv run python scripts/run_v16_bo.py           # Bayesian optimization (Concrete, Yacht, Airfoil)
uv run modal run --detach modal_app.py::v7    # full run on Modal
uv run python scripts/make_figures.py
uv run ruff check . && uv run pytest
```
Test batches never go into context, training, selection or calibration (`tests/`).

No LightGBM: its OpenMP runtime deadlocks next to PyTorch on macOS.
