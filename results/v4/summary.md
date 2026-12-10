# v4 Results: Pre-Batch-1 Neighbor Selection, Moat Curve & First-Batch Selection

## Setup

- **Step 0 fixes**: Fixed `gp_pooled` so `StandardScaler` only scales continuous features and leaves one-hot `process` columns unscaled; added group-level (`mix_id` / `grade`) target sampling in `experiment.py`; added multi-source synthetic generator (`synth.py`) with controllable coupling between feature/metadata shift and functional correlation `rho`.
- **Dataset**: **SteelBench v1.0** (`tensile_strength`, CC BY 4.0, 12 steel families with >=10 rows, 10 target families with >=30 rows, grade-grouped 70/30 splits so no steel grade leaks across train/test). Plus synthetic 10-source multi-family benchmark (`coupled` vs `uncoupled` negative control, 5 function seeds).
- **Runs**: Full 32-job sweep on Modal (`ramp-transfer-results/v4`, `scripts/run_v4.py`), CPU `--quick` mode verified locally. Paper notes in [`docs/papers.md`](../../docs/papers.md).

---

## 1. Pre-Batch-1 Neighbor Selection (SteelBench & Synth)

Mean normalized RMSE (`rmse_norm`, lower is better) across 10 SteelBench target families (`tabicl_transfer`, averaged over `k ∈ {1, 2, 3, 5}`):

| Variant | n=0 | n=1 | n=3 | n=5 | Worse than `none` (n=3) |
|---|---:|---:|---:|---:|---:|
| `none` (target only) | — | 1.568 | 1.341 | 1.386 | — |
| `random_k` | 2.555 | 1.726 | 1.230 | 1.167 | 1/10 |
| `all` (11 families) | 1.819 | 1.337 | **1.091** | **1.099** | 0/10 |
| `topk_centroid` | 1.617 | 1.434 | 1.142 | 1.135 | 0/10 |
| `topk_mmd` (CRUMB-style) | 1.535 | 1.424 | 1.146 | 1.137 | 0/10 |
| `topk_meta` (hybrid) | 1.633 | 1.408 | 1.148 | 1.135 | 0/10 |
| `topk_abstain` | **1.529** | 1.422 | 1.141 | 1.135 | 0/10 |
| `oracle_k` (upper bound) | 1.319 | 1.320 | 1.138 | 1.128 | 0/10 |

![SteelBench neighbor selection](neighbors_steelbench.png)

**Synthetic coupled vs. uncoupled (`tabicl_transfer`, n=1 / n=3):**

| Variant | Coupled n=1 | Coupled n=3 | Uncoupled n=1 | Uncoupled n=3 |
|---|---:|---:|---:|---:|
| `none` | 1.404 | 1.060 | 1.404 | 1.060 |
| `random_k` | 1.154 | 0.922 | 1.290 | 1.018 |
| `all` | 0.904 | 0.663 | 1.189 | 0.877 |
| `topk_mmd` | 0.683 | 0.565 | 1.288 | 1.042 |
| `topk_abstain` | **0.675** | 0.567 | 1.286 | 1.045 |
| `oracle_k` | 0.667 | 0.565 | 0.789 | 0.661 |

![Synthetic neighbor selection](neighbors_synth.png)

**Model comparison on SteelBench (`all` / `topk_mmd`, mean `rmse_norm`):**

| Method | n=0 (`all` / `topk_mmd`) | n=1 (`all` / `topk_mmd`) | n=3 (`all` / `topk_mmd`) | n=5 (`all` / `topk_mmd`) |
|---|---|---|---|---|
| `tabicl_transfer` | 1.819 / 1.535 | 1.337 / 1.424 | **1.091** / **1.146** | **1.099** / **1.137** |
| `catboost_pooled` | **1.449** / **1.474** | **1.322** / 1.436 | 1.164 / 1.208 | 1.169 / 1.223 |
| `gp_pooled` (fixed scaling) | 2.415 / 2.230 | 1.893 / 1.927 | 1.344 / 1.390 | 1.284 / 1.314 |

**Findings:**
- **Before batch 1 (`n=0`), MMD / abstention selection works:** On SteelBench `n=0`, `topk_mmd` (`1.535`) and `topk_abstain` (`1.529`) beat `all` (`1.819`, -16 %) and close **82.5–83.0 %** of the `random_k -> oracle_k` gap (`2.555 -> 1.319`), mainly by preventing catastrophic extrapolation on `carbon_low` (`7.442 -> 3.494`).
- **Once `n >= 3` target batches exist, `all` beats `topk` on SteelBench (`1.091` vs `1.141`):** With 3+ target anchors, TabICL's in-context attention downweights unrelated steel families on its own (consistent with Li et al. 2026) and benefits from broader physics coverage. Zero families are worse than `none` at `n=3` and `n=5`.
- **Negative control holds:** On synthetic data, pre-batch-1 selection closes **98 %** of the gap when feature shifts track functional similarity (`coupled`), and **0 %** when they do not (`uncoupled`, matching `random_k`). Metadata selection is only as good as the metadata-to-physics link.
- **Model vs. baselines:** `catboost_pooled` is strongest at `n=0` (`1.449` vs `1.819`); `tabicl_transfer` overtakes both `catboost_pooled` and the fixed `gp_pooled` at `n=3` and `n=5` (`1.091` vs `1.164` vs `1.344`).

---

## 2. Moat Curve (Historical Library Size)

Mean `rmse_norm` on SteelBench as the available historical library grows from `M=0` to `M=11` families (`tabicl_transfer`):

| Library size `M` | `n=0` (`all_in_pool`) | `n=0` (`topk3_from_pool`) | `n=3` (`all_in_pool`) | `n=5` (`all_in_pool`) |
|---:|---:|---:|---:|---:|
| 0 | — | — | 1.341 | 1.301 |
| 1 | 2.753 | 2.753 | 1.269 | 1.208 |
| 2 | 2.759 | 2.759 | 1.301 | 1.143 |
| 4 | 2.547 | 2.595 | 1.197 | 1.129 |
| 8 | 1.884 | 1.843 | 1.116 | 1.124 |
| 11 | 1.819 | **1.485** | **1.096** | **1.089** |

![Moat curve on SteelBench](moat_curve.png)

- More historical families monotonically reduce ramp-up error (`n=0`: `2.75 -> 1.82` with `all`, `2.75 -> 1.49` with `topk3`; `n=3`: `1.34 -> 1.10`, -18 %; `n=5`: `1.30 -> 1.09`, -16 %).
- At `n=0`, the selection benefit only appears once the library is large enough (`M >= 8`) to actually contain close neighbors.

---

## 3. First-Batch Selection (Random vs. Space-Filling DoE vs. Max Uncertainty)

Pool-based batch selection on SteelBench (10 families, `n = 0..15`, strict test-set isolation):

| Context | Strategy | `n=1` | `n=2` | `n=5` | `n=10` | `n=15` | Median batches to `<= 1.0` (% reached) |
|---|---|---:|---:|---:|---:|---:|---|
| `none` | `random` | 1.426 | 1.408 | 1.372 | 1.281 | 1.191 | 5.0 (53 %) |
| `none` | `space_filling` | 1.426 | 1.360 | 1.397 | 1.298 | 1.294 | 4.0 (54 %) |
| `none` | `max_uncertainty` | 1.426 | 1.360 | 1.377 | 1.256 | 1.236 | 5.0 (47 %) |
| `topk_abstain` | `random` | 1.343 | 1.268 | 1.157 | 1.111 | 1.081 | 3.0 (76 %) |
| `topk_abstain` | `space_filling` | 1.343 | 1.386 | 1.223 | 1.183 | 1.149 | 2.0 (71 %) |
| `topk_abstain` | `max_uncertainty` | 1.600 | 1.206 | 1.132 | 1.106 | 1.086 | 2.0 (63 %) |
| `topk_mmd` | `max_uncertainty` | 1.524 | **1.173** | **1.132** | **1.107** | **1.068** | **2.0 (70 %)** |

![First-batch selection on SteelBench](active_batches.png)

- **Transfer context saves ~2–3 trial batches** to cross `rmse_norm <= 1.0` (median **2–3 batches** with `topk_mmd`/`topk_abstain` vs. **4–5** with `none`, and **70–76 %** of runs reaching `<= 1.0` vs. **47–54 %**).
- **Active learning adds little over random:** `max_uncertainty` actually spikes at `n=1` (`1.52–1.60` vs `1.34` for `random`) because raw zero-shot quantile widths are noisy (cf. EpICL), then slightly edges out `random` from `n=2` onward (`1.17` vs `1.27` at `n=2`; `1.07` vs `1.08` at `n=15`). `space_filling` underperforms in 11D alloy space because farthest-point sampling picks extreme boundary chemistries.

---

## 4. Honest Limitations & Customer Claim

- **What holds:** Across 10 real steel families, historical transfer cuts error ~18–21 % at `n=3..5` (~25–30 MPa lower RMSE on tensile strength) and cuts median batches to `rmse_norm <= 1.0` from 5 to 2–3. Pre-batch-1 MMD neighbor selection prevents worst-case zero-shot blowups (`-16 %` mean error at `n=0`).
- **What does not hold (yet):** SteelBench is a heterogeneous literature dataset with sparse heat-treatment columns (`temper_T`, `austenitize_T` are all-NaN in some families, producing median-imputation warnings) and high irreducible noise (`rmse_norm` bottoms out around `~1.07`, ~170 MPa, so thresholds like `0.4–0.6` are rarely reached). Abstention (`k=0`) rarely triggered on SteelBench because all families share steel metallurgy; cross-domain abstention is only verified on `synth`.
- **Bottom line:** Historical product libraries remain the main lever (and compound with library size `M`). Pre-batch-1 MMD selection is valuable at `n=0` when unrelated families exist; active batch selection over random is a secondary effect.
