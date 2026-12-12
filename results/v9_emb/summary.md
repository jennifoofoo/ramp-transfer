# v9 / Track C: NHTSA recall early warning for new model years

21 held-out model years, mean test positive rate 0.211, mean test size 371. AP = average precision (base rate = positive rate).

| method | auc_median | auc_mean | ap_mean | within_group_auc | n_targets |
|---|---|---|---|---|---|
| tabicl\|text_only\|family | 0.522 | 0.562 | 0.258 | 0.513 | 21 |
| tabicl\|full\|family | 0.646 | 0.660 | 0.420 | 0.622 | 21 |
| base_volume | 0.649 | 0.673 | 0.438 | 0.875 | 21 |
| catboost\|full\|family | 0.677 | 0.674 | 0.375 | 0.520 | 21 |
| base_comp | 0.697 | 0.682 | 0.452 | 0.500 | 21 |
| catboost\|full\|no_family | 0.698 | 0.688 | 0.381 | 0.526 | 21 |
| tabicl\|no_text\|family | 0.702 | 0.673 | 0.416 | 0.657 | 21 |
| tabicl\|full\|no_family | 0.712 | 0.709 | 0.421 | 0.356 | 21 |
| catboost\|no_text\|family | 0.774 | 0.687 | 0.413 | 0.531 | 21 |

## Paired AUC differences (mean over model years, 95 % bootstrap CI; wins/losses = per-target CI excludes 0)

| pair | mean_diff | lo | hi | wins | losses | n |
|---|---|---|---|---|---|---|
| TabICL vs CatBoost | -0.015 | -0.075 | 0.045 | 7 | 4 | 21 |
| text value (TabICL) | -0.013 | -0.036 | 0.010 | 5 | 6 | 21 |
| text value (CatBoost) | -0.013 | -0.061 | 0.040 | 2 | 9 | 21 |
| predecessor value (TabICL) | -0.049 | -0.121 | 0.022 | 7 | 11 | 21 |
| predecessor value (CatBoost) | -0.014 | -0.058 | 0.034 | 4 | 8 | 21 |
| TabICL vs volume heuristic | -0.013 | -0.110 | 0.073 | 5 | 4 | 21 |
