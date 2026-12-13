# v13: Backblaze, held-out drive models (train: other models 2023, test: held-out model 2024)

y = drive fails within 30 days of a monthly snapshot. Rule = smoothed failure rate per age bin, maker and capacity (drive-months as denominator).

| method | median | mean | count |
|---|---|---|---|
| rule | 0.502 | 0.517 | 20 |
| tabicl\|meta | 0.526 | 0.526 | 20 |
| catboost\|meta | 0.545 | 0.547 | 20 |
| tabicl\|meta+tele | 0.860 | 0.832 | 20 |
| catboost\|tele | 0.869 | 0.830 | 20 |
| catboost\|meta+tele | 0.872 | 0.835 | 20 |

## Paired AUC differences (mean over held-out models, 95 % CI; wins/losses = per-model CI excludes 0)

| pair | mean_diff | lo | hi | wins | losses | n |
|---|---|---|---|---|---|---|
| telemetry + metadata vs rule | 0.318 | 0.270 | 0.359 | 20 | 0 | 20 |
| telemetry value (CatBoost) | 0.288 | 0.241 | 0.332 | 19 | 0 | 20 |
| telemetry value (TabICL) | 0.306 | 0.261 | 0.351 | 20 | 0 | 20 |
| TabICL vs CatBoost | -0.003 | -0.011 | 0.005 | 0 | 4 | 20 |
| metadata model vs rule | 0.030 | 0.012 | 0.050 | 8 | 0 | 20 |
