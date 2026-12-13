# v9 / Track C: NHTSA recall early warning for new model years

21 held-out model years, mean test positive rate 0.211, mean test size 371. AP = average precision (base rate = positive rate).

| method | auc_median | auc_mean | ap_mean | within_group_auc | n_targets |
|---|---|---|---|---|---|
| base_llm | 0.467 | 0.482 | 0.243 | 0.515 | 21 |
| tabicl\|text_only\|family | 0.474 | 0.480 | 0.235 | 0.463 | 21 |
| base_volume | 0.649 | 0.673 | 0.438 | 0.875 | 21 |
| tabicl\|full\|family | 0.656 | 0.649 | 0.400 | 0.469 | 21 |
| catboost\|full\|family | 0.668 | 0.670 | 0.426 | 0.432 | 21 |
| base_comp | 0.697 | 0.682 | 0.452 | 0.500 | 21 |
| tabicl\|no_text\|family | 0.699 | 0.671 | 0.410 | 0.655 | 21 |
| tabicl\|full\|no_family | 0.724 | 0.693 | 0.405 | 0.465 | 21 |
| catboost\|full\|no_family | 0.757 | 0.702 | 0.443 | 0.489 | 21 |
| catboost\|no_text\|family | 0.774 | 0.687 | 0.413 | 0.531 | 21 |

## Paired AUC differences (mean over model years, 95 % bootstrap CI; wins/losses = per-target CI excludes 0)

| pair | mean_diff | lo | hi | wins | losses | n |
|---|---|---|---|---|---|---|
| TabICL vs CatBoost | -0.021 | -0.070 | 0.037 | 5 | 7 | 21 |
| text value (TabICL) | -0.022 | -0.053 | 0.008 | 6 | 9 | 21 |
| text value (CatBoost) | -0.017 | -0.059 | 0.016 | 4 | 5 | 21 |
| predecessor value (TabICL) | -0.044 | -0.109 | 0.029 | 3 | 10 | 21 |
| predecessor value (CatBoost) | -0.032 | -0.076 | 0.013 | 4 | 8 | 21 |
| TabICL vs volume heuristic | -0.023 | -0.117 | 0.061 | 6 | 5 | 21 |
| LLM component rule vs component rule | -0.200 | -0.274 | -0.127 | 2 | 15 | 21 |
| CatBoost + LLM fields vs component rule | -0.012 | -0.067 | 0.044 | 7 | 6 | 21 |
| TabICL + LLM fields vs component rule | -0.033 | -0.108 | 0.044 | 7 | 9 | 21 |
