# v9 / Track C: NHTSA recall early warning for new model years

21 held-out model years, mean test positive rate 0.211, mean test size 371. AP = average precision (base rate = positive rate).

| method | auc_median | auc_mean | ap_mean | within_group_auc | n_targets |
|---|---|---|---|---|---|
| tabicl\|text_only\|family | 0.524 | 0.535 | 0.239 | 0.419 | 21 |
| catboost\|full\|no_family | 0.620 | 0.658 | 0.374 | 0.438 | 21 |
| tabicl\|full\|family | 0.641 | 0.669 | 0.428 | 0.535 | 21 |
| base_volume | 0.649 | 0.673 | 0.438 | 0.875 | 21 |
| catboost\|full\|family | 0.672 | 0.668 | 0.388 | 0.396 | 21 |
| base_comp | 0.697 | 0.682 | 0.452 | 0.500 | 21 |
| tabicl\|no_text\|family | 0.702 | 0.673 | 0.416 | 0.657 | 21 |
| tabicl\|full\|no_family | 0.707 | 0.688 | 0.406 | 0.425 | 21 |
| catboost\|no_text\|family | 0.774 | 0.687 | 0.413 | 0.531 | 21 |

## Paired AUC differences (mean over model years, 95 % bootstrap CI; wins/losses = per-target CI excludes 0)

| pair | mean_diff | lo | hi | wins | losses | n |
|---|---|---|---|---|---|---|
| TabICL vs CatBoost | 0.001 | -0.061 | 0.071 | 6 | 5 | 21 |
| text value (TabICL) | -0.004 | -0.038 | 0.029 | 5 | 7 | 21 |
| text value (CatBoost) | -0.019 | -0.094 | 0.051 | 6 | 6 | 21 |
| predecessor value (TabICL) | -0.019 | -0.096 | 0.066 | 6 | 9 | 21 |
| predecessor value (CatBoost) | 0.010 | -0.046 | 0.069 | 5 | 6 | 21 |
| TabICL vs volume heuristic | -0.004 | -0.106 | 0.086 | 5 | 6 | 21 |
