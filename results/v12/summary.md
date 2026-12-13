# v12: SCANIA Component X, unseen truck variants (5-fold GroupKFold over the spec tuple)

y = workshop-verified Component X repair within H time steps after a random evaluation time t*.

| h | method | auc | n | pos |
|---|---|---|---|---|
| 24 | rule_age | 0.674 | 21007 | 0.015 |
| 24 | rule_age_spec | 0.688 | 21007 | 0.015 |
| 24 | tabicl\|meta | 0.709 | 21007 | 0.015 |
| 24 | catboost\|meta | 0.733 | 21007 | 0.015 |
| 24 | catboost\|meta+tele | 0.769 | 21007 | 0.015 |
| 24 | tabicl\|meta+tele | 0.779 | 21007 | 0.015 |
| 24 | catboost\|tele | 0.781 | 21007 | 0.015 |
| 48 | rule_age | 0.695 | 18579 | 0.034 |
| 48 | rule_age_spec | 0.702 | 18579 | 0.034 |
| 48 | tabicl\|meta | 0.744 | 18579 | 0.034 |
| 48 | catboost\|meta | 0.759 | 18579 | 0.034 |
| 48 | catboost\|meta+tele | 0.805 | 18579 | 0.034 |
| 48 | catboost\|tele | 0.806 | 18579 | 0.034 |
| 48 | tabicl\|meta+tele | 0.810 | 18579 | 0.034 |

## Paired AUC differences (95 % bootstrap CI)

| h | pair | diff | lo | hi |
|---|---|---|---|---|
| 48 | telemetry + spec vs rule | 0.103 | 0.087 | 0.121 |
| 48 | telemetry value (CatBoost) | 0.046 | 0.030 | 0.063 |
| 48 | telemetry value (TabICL) | 0.065 | 0.049 | 0.079 |
| 48 | TabICL vs CatBoost | 0.005 | -0.005 | 0.013 |
| 48 | spec model vs rule | 0.057 | 0.039 | 0.076 |
| 24 | telemetry + spec vs rule | 0.082 | 0.054 | 0.111 |
| 24 | telemetry value (CatBoost) | 0.036 | 0.010 | 0.064 |
| 24 | telemetry value (TabICL) | 0.070 | 0.047 | 0.094 |
| 24 | TabICL vs CatBoost | 0.010 | -0.008 | 0.028 |
| 24 | spec model vs rule | 0.045 | 0.015 | 0.071 |
