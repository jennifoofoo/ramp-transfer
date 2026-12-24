# v16 — Bayesian Optimization: TabICL Quantile EI vs. Gaussian Process vs. CatBoost

Metric: **Normalized Simple Regret** `(y_opt - best_y) / (y_opt - y_min)` — **lower is better** (0.000 = global optimum found).

## Experiment 1: From-Scratch BO on 3 Engineering Benchmarks

| benchmark | n_obs | catboost_ei | gp_ei | random | tabicl_ei |
| --- | --- | --- | --- | --- | --- |
| airfoil | 18 | 0.1159 | 0.0214 | 0.2632 | 0.0600 |
| airfoil | 30 | 0.0520 | 0.0000 | 0.2370 | 0.0145 |
| concrete | 18 | 0.1154 | 0.0883 | 0.1815 | 0.0631 |
| concrete | 30 | 0.0484 | 0.0629 | 0.1383 | 0.0000 |
| yacht | 18 | 0.0010 | 0.0002 | 0.0033 | 0.0001 |
| yacht | 30 | 0.0005 | 0.0001 | 0.0018 | 0.0000 |

## Experiment 2: Transfer BO across 4 Concrete Binder Families

| n_obs | catboost_transfer_ei | gp_ei | random | tabicl_ei | tabicl_transfer_ei |
| --- | --- | --- | --- | --- | --- |
| 5 | 0.1293 | 0.3017 | 0.3321 | 0.2033 | 0.0950 |
| 10 | 0.0473 | 0.1159 | 0.2432 | 0.0817 | 0.0396 |
| 23 | 0.0096 | 0.0333 | 0.1486 | 0.0108 | 0.0027 |
