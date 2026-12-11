# v8 / Track C: sp2020 strict cold start

## E1/E2: AUC over held-out device types (median, worst device, median within-servicepoint AUC)

| target | kind | n | method | variant | devices | auc_median | auc_worst | auc_within_sp | brier |
|---|---|---|---|---|---|---|---|---|---|
| y_needs_part | known | 0 | base_sp | full | 18 | 0.973 | 0.561 | 0.500 | 0.037 |
| y_needs_part | known | 0 | catboost_pooled | full | 18 | 0.977 | 0.607 | 0.594 | 0.047 |
| y_needs_part | known | 0 | catboost_pooled | no_sp | 18 | 0.765 | 0.555 | 0.536 | 0.162 |
| y_needs_part | known | 0 | catboost_target | full | 18 | 0.500 | 0.500 | 0.500 | 0.250 |
| y_needs_part | known | 0 | tabicl_target | full | 18 | 0.500 | 0.500 | 0.500 | 0.250 |
| y_needs_part | known | 0 | tabicl_transfer | full | 18 | 0.972 | 0.600 | 0.491 | 0.066 |
| y_needs_part | known | 0 | tabicl_transfer | no_sp | 18 | 0.739 | 0.560 | 0.498 | 0.176 |
| y_needs_part | known | 10 | base_sp | full | 18 | 0.973 | 0.561 | 0.500 | 0.037 |
| y_needs_part | known | 10 | catboost_pooled | full | 18 | 0.976 | 0.599 | 0.537 | 0.048 |
| y_needs_part | known | 10 | catboost_target | full | 18 | 0.745 | 0.463 | 0.546 | 0.220 |
| y_needs_part | known | 10 | tabicl_target | full | 18 | 0.855 | 0.487 | 0.569 | 0.160 |
| y_needs_part | known | 10 | tabicl_transfer | full | 18 | 0.973 | 0.577 | 0.463 | 0.059 |
| y_needs_part | known | 50 | base_sp | full | 18 | 0.973 | 0.561 | 0.500 | 0.037 |
| y_needs_part | known | 50 | catboost_pooled | full | 18 | 0.976 | 0.616 | 0.542 | 0.050 |
| y_needs_part | known | 50 | catboost_pooled | no_sp | 18 | 0.764 | 0.545 | 0.537 | 0.166 |
| y_needs_part | known | 50 | catboost_target | full | 18 | 0.927 | 0.352 | 0.550 | 0.112 |
| y_needs_part | known | 50 | tabicl_target | full | 18 | 0.957 | 0.582 | 0.563 | 0.083 |
| y_needs_part | known | 50 | tabicl_transfer | full | 18 | 0.972 | 0.600 | 0.458 | 0.058 |
| y_needs_part | known | 50 | tabicl_transfer | no_sp | 18 | 0.728 | 0.555 | 0.499 | 0.184 |
| y_needs_part | known | 200 | base_sp | full | 18 | 0.973 | 0.561 | 0.500 | 0.037 |
| y_needs_part | known | 200 | catboost_pooled | full | 18 | 0.974 | 0.597 | 0.510 | 0.048 |
| y_needs_part | known | 200 | catboost_pooled | no_sp | 18 | 0.786 | 0.544 | 0.509 | 0.156 |
| y_needs_part | known | 200 | catboost_target | full | 18 | 0.964 | 0.580 | 0.546 | 0.059 |
| y_needs_part | known | 200 | tabicl_target | full | 18 | 0.973 | 0.615 | 0.568 | 0.060 |
| y_needs_part | known | 200 | tabicl_transfer | full | 18 | 0.975 | 0.595 | 0.479 | 0.054 |
| y_needs_part | known | 200 | tabicl_transfer | no_sp | 18 | 0.746 | 0.565 | 0.497 | 0.170 |
| y_needs_part | late | 0 | base_sp | full | 5 | 0.662 | 0.450 | 0.500 | 0.294 |
| y_needs_part | late | 0 | catboost_pooled | full | 5 | 0.705 | 0.284 | 0.440 | 0.282 |
| y_needs_part | late | 0 | catboost_pooled | no_sp | 5 | 0.694 | 0.488 | 0.495 | 0.249 |
| y_needs_part | late | 0 | catboost_target | full | 5 | 0.500 | 0.500 | 0.500 | 0.250 |
| y_needs_part | late | 0 | tabicl_target | full | 5 | 0.500 | 0.500 | 0.500 | 0.250 |
| y_needs_part | late | 0 | tabicl_transfer | full | 5 | 0.716 | 0.436 | 0.488 | 0.244 |
| y_needs_part | late | 0 | tabicl_transfer | no_sp | 5 | 0.667 | 0.472 | 0.416 | 0.237 |
| y_needs_part | late | 10 | base_sp | full | 5 | 0.662 | 0.450 | 0.500 | 0.293 |
| y_needs_part | late | 10 | catboost_pooled | full | 5 | 0.707 | 0.432 | 0.463 | 0.235 |
| y_needs_part | late | 10 | catboost_target | full | 5 | 0.584 | 0.553 | 0.607 | 0.336 |
| y_needs_part | late | 10 | tabicl_target | full | 5 | 0.653 | 0.611 | 0.591 | 0.238 |
| y_needs_part | late | 10 | tabicl_transfer | full | 5 | 0.700 | 0.468 | 0.501 | 0.215 |
| y_needs_part | late | 30 | base_sp | full | 5 | 0.662 | 0.450 | 0.500 | 0.289 |
| y_needs_part | late | 30 | catboost_pooled | full | 5 | 0.697 | 0.504 | 0.489 | 0.240 |
| y_needs_part | late | 30 | catboost_pooled | no_sp | 5 | 0.692 | 0.488 | 0.502 | 0.250 |
| y_needs_part | late | 30 | catboost_target | full | 5 | 0.581 | 0.475 | 0.507 | 0.362 |
| y_needs_part | late | 30 | tabicl_target | full | 5 | 0.608 | 0.464 | 0.515 | 0.285 |
| y_needs_part | late | 30 | tabicl_transfer | full | 5 | 0.705 | 0.356 | 0.529 | 0.213 |
| y_needs_part | late | 30 | tabicl_transfer | no_sp | 5 | 0.688 | 0.492 | 0.540 | 0.217 |
| y_sla_miss | known | 0 | base_sp | full | 18 | 0.725 | 0.566 | 0.500 | 0.195 |
| y_sla_miss | known | 0 | catboost_pooled | full | 18 | 0.735 | 0.668 | 0.631 | 0.201 |
| y_sla_miss | known | 0 | catboost_pooled | no_sp | 18 | 0.698 | 0.640 | 0.627 | 0.224 |
| y_sla_miss | known | 0 | catboost_target | full | 18 | 0.500 | 0.500 | 0.500 | 0.250 |
| y_sla_miss | known | 0 | tabicl_target | full | 18 | 0.500 | 0.500 | 0.500 | 0.250 |
| y_sla_miss | known | 0 | tabicl_transfer | full | 18 | 0.774 | 0.665 | 0.612 | 0.185 |
| y_sla_miss | known | 0 | tabicl_transfer | no_sp | 18 | 0.730 | 0.670 | 0.621 | 0.205 |
| y_sla_miss | known | 10 | base_sp | full | 18 | 0.725 | 0.566 | 0.500 | 0.195 |
| y_sla_miss | known | 10 | catboost_pooled | full | 18 | 0.745 | 0.659 | 0.608 | 0.202 |
| y_sla_miss | known | 10 | catboost_target | full | 18 | 0.558 | 0.403 | 0.544 | 0.304 |
| y_sla_miss | known | 10 | tabicl_target | full | 18 | 0.593 | 0.322 | 0.535 | 0.259 |
| y_sla_miss | known | 10 | tabicl_transfer | full | 18 | 0.756 | 0.676 | 0.623 | 0.185 |
| y_sla_miss | known | 50 | base_sp | full | 18 | 0.725 | 0.566 | 0.500 | 0.195 |
| y_sla_miss | known | 50 | catboost_pooled | full | 18 | 0.743 | 0.668 | 0.620 | 0.202 |
| y_sla_miss | known | 50 | catboost_pooled | no_sp | 18 | 0.702 | 0.632 | 0.619 | 0.227 |
| y_sla_miss | known | 50 | catboost_target | full | 18 | 0.644 | 0.537 | 0.560 | 0.266 |
| y_sla_miss | known | 50 | tabicl_target | full | 18 | 0.658 | 0.569 | 0.523 | 0.224 |
| y_sla_miss | known | 50 | tabicl_transfer | full | 18 | 0.758 | 0.662 | 0.613 | 0.188 |
| y_sla_miss | known | 50 | tabicl_transfer | no_sp | 18 | 0.737 | 0.650 | 0.630 | 0.200 |
| y_sla_miss | known | 200 | base_sp | full | 18 | 0.725 | 0.566 | 0.500 | 0.194 |
| y_sla_miss | known | 200 | catboost_pooled | full | 18 | 0.742 | 0.670 | 0.605 | 0.202 |
| y_sla_miss | known | 200 | catboost_pooled | no_sp | 18 | 0.719 | 0.661 | 0.622 | 0.212 |
| y_sla_miss | known | 200 | catboost_target | full | 18 | 0.700 | 0.632 | 0.590 | 0.227 |
| y_sla_miss | known | 200 | tabicl_target | full | 18 | 0.752 | 0.616 | 0.566 | 0.188 |
| y_sla_miss | known | 200 | tabicl_transfer | full | 18 | 0.757 | 0.671 | 0.601 | 0.189 |
| y_sla_miss | known | 200 | tabicl_transfer | no_sp | 18 | 0.730 | 0.677 | 0.609 | 0.199 |
| y_sla_miss | late | 0 | base_sp | full | 5 | 0.515 | 0.506 | 0.500 | 0.295 |
| y_sla_miss | late | 0 | catboost_pooled | full | 5 | 0.549 | 0.453 | 0.486 | 0.271 |
| y_sla_miss | late | 0 | catboost_pooled | no_sp | 5 | 0.567 | 0.459 | 0.510 | 0.279 |
| y_sla_miss | late | 0 | catboost_target | full | 5 | 0.500 | 0.500 | 0.500 | 0.250 |
| y_sla_miss | late | 0 | tabicl_target | full | 5 | 0.500 | 0.500 | 0.500 | 0.250 |
| y_sla_miss | late | 0 | tabicl_transfer | full | 5 | 0.678 | 0.545 | 0.575 | 0.232 |
| y_sla_miss | late | 0 | tabicl_transfer | no_sp | 5 | 0.589 | 0.489 | 0.579 | 0.256 |
| y_sla_miss | late | 10 | base_sp | full | 5 | 0.515 | 0.506 | 0.500 | 0.293 |
| y_sla_miss | late | 10 | catboost_pooled | full | 5 | 0.546 | 0.516 | 0.573 | 0.239 |
| y_sla_miss | late | 10 | catboost_target | full | 5 | 0.546 | 0.360 | 0.576 | 0.274 |
| y_sla_miss | late | 10 | tabicl_target | full | 5 | 0.476 | 0.385 | 0.453 | 0.264 |
| y_sla_miss | late | 10 | tabicl_transfer | full | 5 | 0.606 | 0.518 | 0.582 | 0.224 |
| y_sla_miss | late | 30 | base_sp | full | 5 | 0.526 | 0.506 | 0.500 | 0.299 |
| y_sla_miss | late | 30 | catboost_pooled | full | 5 | 0.523 | 0.464 | 0.486 | 0.233 |
| y_sla_miss | late | 30 | catboost_pooled | no_sp | 5 | 0.523 | 0.507 | 0.538 | 0.240 |
| y_sla_miss | late | 30 | catboost_target | full | 5 | 0.470 | 0.410 | 0.476 | 0.296 |
| y_sla_miss | late | 30 | tabicl_target | full | 5 | 0.513 | 0.461 | 0.477 | 0.240 |
| y_sla_miss | late | 30 | tabicl_transfer | full | 5 | 0.606 | 0.522 | 0.583 | 0.223 |
| y_sla_miss | late | 30 | tabicl_transfer | no_sp | 5 | 0.546 | 0.484 | 0.478 | 0.229 |

## E1: AUC(TabICL transfer) minus rival, mean over devices with 95 % bootstrap CI

| target | kind | n | rival | devices | mean_diff | ci_lo | ci_hi | devices_sig_better | devices_sig_worse |
|---|---|---|---|---|---|---|---|---|---|
| y_cost_estimate | known | 0 | base_sp | 18 | 0.173 | 0.124 | 0.218 | 14 | 0 |
| y_cost_estimate | known | 0 | catboost_pooled | 18 | -0.009 | -0.020 | 0.003 | 0 | 2 |
| y_cost_estimate | known | 50 | base_sp | 18 | 0.160 | 0.096 | 0.216 | 14 | 0 |
| y_cost_estimate | known | 50 | catboost_pooled | 18 | -0.009 | -0.027 | 0.008 | 1 | 2 |
| y_cost_estimate | late | 0 | base_sp | 5 | 0.301 | 0.301 | 0.301 | 1 | 0 |
| y_cost_estimate | late | 0 | catboost_pooled | 5 | 0.055 | 0.055 | 0.055 | 0 | 0 |
| y_needs_part | known | 0 | base_sp | 18 | 0.003 | -0.002 | 0.008 | 1 | 0 |
| y_needs_part | known | 0 | catboost_pooled | 18 | -0.003 | -0.006 | 0.000 | 1 | 0 |
| y_needs_part | known | 0 | tabicl_target | 18 | 0.448 | 0.404 | 0.475 | 18 | 0 |
| y_needs_part | known | 10 | base_sp | 18 | 0.003 | -0.002 | 0.010 | 1 | 0 |
| y_needs_part | known | 10 | catboost_pooled | 18 | -0.002 | -0.006 | 0.002 | 0 | 1 |
| y_needs_part | known | 10 | tabicl_target | 18 | 0.152 | 0.106 | 0.210 | 18 | 0 |
| y_needs_part | known | 50 | base_sp | 18 | 0.003 | -0.001 | 0.008 | 1 | 1 |
| y_needs_part | known | 50 | catboost_pooled | 18 | -0.003 | -0.006 | 0.001 | 0 | 1 |
| y_needs_part | known | 50 | tabicl_target | 18 | 0.019 | 0.006 | 0.033 | 8 | 0 |
| y_needs_part | known | 200 | base_sp | 18 | 0.003 | -0.001 | 0.008 | 1 | 1 |
| y_needs_part | known | 200 | catboost_pooled | 18 | -0.000 | -0.003 | 0.002 | 0 | 1 |
| y_needs_part | known | 200 | tabicl_target | 18 | -0.001 | -0.004 | 0.002 | 0 | 0 |
| y_needs_part | late | 0 | base_sp | 5 | 0.025 | -0.005 | 0.056 | 0 | 0 |
| y_needs_part | late | 0 | catboost_pooled | 5 | 0.026 | -0.035 | 0.093 | 0 | 0 |
| y_needs_part | late | 0 | tabicl_target | 5 | 0.156 | 0.040 | 0.235 | 3 | 0 |
| y_needs_part | late | 10 | base_sp | 5 | 0.032 | 0.002 | 0.063 | 0 | 0 |
| y_needs_part | late | 10 | catboost_pooled | 5 | 0.005 | -0.049 | 0.035 | 0 | 0 |
| y_needs_part | late | 10 | tabicl_target | 5 | 0.013 | -0.078 | 0.070 | 0 | 0 |
| y_needs_part | late | 30 | base_sp | 5 | 0.012 | -0.042 | 0.050 | 0 | 0 |
| y_needs_part | late | 30 | catboost_pooled | 5 | -0.031 | -0.091 | 0.014 | 0 | 0 |
| y_needs_part | late | 30 | tabicl_target | 5 | 0.065 | -0.026 | 0.133 | 0 | 0 |
| y_nff_proxy | known | 0 | base_sp | 18 | 0.055 | 0.038 | 0.071 | 13 | 0 |
| y_nff_proxy | known | 0 | catboost_pooled | 18 | 0.005 | -0.003 | 0.014 | 3 | 0 |
| y_nff_proxy | known | 50 | base_sp | 18 | 0.060 | 0.043 | 0.076 | 14 | 0 |
| y_nff_proxy | known | 50 | catboost_pooled | 18 | 0.013 | 0.002 | 0.025 | 4 | 0 |
| y_nff_proxy | late | 0 | base_sp | 5 | 0.001 | -0.036 | 0.048 | 0 | 0 |
| y_nff_proxy | late | 0 | catboost_pooled | 5 | 0.038 | 0.015 | 0.056 | 0 | 0 |
| y_sla_miss | known | 0 | base_sp | 18 | 0.043 | 0.025 | 0.061 | 9 | 1 |
| y_sla_miss | known | 0 | catboost_pooled | 18 | 0.025 | 0.013 | 0.035 | 8 | 0 |
| y_sla_miss | known | 0 | tabicl_target | 18 | 0.263 | 0.244 | 0.280 | 18 | 0 |
| y_sla_miss | known | 10 | base_sp | 18 | 0.039 | 0.021 | 0.058 | 7 | 1 |
| y_sla_miss | known | 10 | catboost_pooled | 18 | 0.016 | 0.004 | 0.028 | 3 | 0 |
| y_sla_miss | known | 10 | tabicl_target | 18 | 0.190 | 0.149 | 0.237 | 17 | 0 |
| y_sla_miss | known | 50 | base_sp | 18 | 0.035 | 0.017 | 0.054 | 8 | 1 |
| y_sla_miss | known | 50 | catboost_pooled | 18 | 0.010 | -0.003 | 0.022 | 4 | 0 |
| y_sla_miss | known | 50 | tabicl_target | 18 | 0.077 | 0.054 | 0.099 | 13 | 0 |
| y_sla_miss | known | 200 | base_sp | 18 | 0.035 | 0.017 | 0.055 | 6 | 1 |
| y_sla_miss | known | 200 | catboost_pooled | 18 | 0.014 | 0.001 | 0.027 | 4 | 1 |
| y_sla_miss | known | 200 | tabicl_target | 18 | 0.017 | 0.002 | 0.032 | 5 | 1 |
| y_sla_miss | late | 0 | base_sp | 5 | 0.089 | 0.015 | 0.165 | 1 | 0 |
| y_sla_miss | late | 0 | catboost_pooled | 5 | 0.047 | -0.007 | 0.100 | 0 | 0 |
| y_sla_miss | late | 0 | tabicl_target | 5 | 0.141 | 0.075 | 0.207 | 2 | 0 |
| y_sla_miss | late | 10 | base_sp | 5 | 0.040 | -0.031 | 0.104 | 0 | 0 |
| y_sla_miss | late | 10 | catboost_pooled | 5 | 0.009 | -0.020 | 0.042 | 0 | 0 |
| y_sla_miss | late | 10 | tabicl_target | 5 | 0.099 | 0.004 | 0.194 | 0 | 0 |
| y_sla_miss | late | 30 | base_sp | 5 | 0.056 | 0.032 | 0.080 | 0 | 0 |
| y_sla_miss | late | 30 | catboost_pooled | 5 | 0.028 | -0.023 | 0.081 | 0 | 0 |
| y_sla_miss | late | 30 | tabicl_target | 5 | 0.062 | 0.002 | 0.122 | 0 | 0 |
| y_status_after | known | 0 | base_sp | 18 | 0.026 | 0.000 | 0.049 | 7 | 1 |
| y_status_after | known | 0 | catboost_pooled | 18 | 0.034 | 0.017 | 0.052 | 6 | 0 |
| y_status_after | known | 50 | base_sp | 18 | 0.030 | 0.003 | 0.053 | 5 | 1 |
| y_status_after | known | 50 | catboost_pooled | 18 | 0.042 | 0.025 | 0.061 | 4 | 0 |
| y_status_after | late | 0 | base_sp | 5 | 0.052 | -0.042 | 0.156 | 0 | 1 |
| y_status_after | late | 0 | catboost_pooled | 5 | -0.051 | -0.088 | -0.014 | 0 | 1 |

## E2: sanity checks (label permutation, example leakage)

| target | perm_auc_median | leak_full | leak_no_sp |
|---|---|---|---|
| y_needs_part | 0.483 | 0.000 | 0.000 |
| y_sla_miss | 0.514 | 0.000 | 0.000 |

## E2: leave-servicepoint-out (n=0, no servicepoint features, test on one unseen servicepoint)

| target | method | sp_tests | auc_median | auc_worst |
|---|---|---|---|---|
| y_needs_part | catboost_pooled | 40 | 0.477 | 0.000 |
| y_needs_part | tabicl_transfer | 40 | 0.526 | 0.024 |
| y_sla_miss | catboost_pooled | 62 | 0.584 | 0.091 |
| y_sla_miss | tabicl_transfer | 62 | 0.599 | 0.358 |

## E5: customer-facing proxy targets

| target | n | method | devices | auc_median | auc_within_sp | pos_rate |
|---|---|---|---|---|---|---|
| y_cost_estimate | 0 | base_sp | 23 | 0.500 | 0.500 | 0.228 |
| y_cost_estimate | 0 | catboost_pooled | 23 | 0.718 | 0.718 | 0.228 |
| y_cost_estimate | 0 | tabicl_transfer | 23 | 0.705 | 0.715 | 0.228 |
| y_cost_estimate | 50 | base_sp | 18 | 0.505 | 0.500 | 0.339 |
| y_cost_estimate | 50 | catboost_pooled | 18 | 0.717 | 0.728 | 0.339 |
| y_cost_estimate | 50 | tabicl_transfer | 18 | 0.697 | 0.740 | 0.339 |
| y_nff_proxy | 0 | base_sp | 23 | 0.694 | 0.500 | 0.447 |
| y_nff_proxy | 0 | catboost_pooled | 23 | 0.752 | 0.630 | 0.447 |
| y_nff_proxy | 0 | tabicl_transfer | 23 | 0.770 | 0.591 | 0.447 |
| y_nff_proxy | 50 | base_sp | 18 | 0.709 | 0.500 | 0.374 |
| y_nff_proxy | 50 | catboost_pooled | 18 | 0.771 | 0.643 | 0.374 |
| y_nff_proxy | 50 | tabicl_transfer | 18 | 0.789 | 0.608 | 0.374 |
| y_status_after | 0 | base_sp | 23 | 0.584 | 0.500 | 0.171 |
| y_status_after | 0 | catboost_pooled | 23 | 0.610 | 0.578 | 0.171 |
| y_status_after | 0 | tabicl_transfer | 23 | 0.628 | 0.576 | 0.171 |
| y_status_after | 50 | base_sp | 18 | 0.611 | 0.500 | 0.184 |
| y_status_after | 50 | catboost_pooled | 18 | 0.627 | 0.528 | 0.184 |
| y_status_after | 50 | tabicl_transfer | 18 | 0.675 | 0.555 | 0.184 |

## E3: y_cycle_days 80 % intervals (P10-P90), medians over devices

| n | method | use_sp | devices | coverage | coverage_worst_device | worst_sp_coverage | width_days | mae_p50_days |
|---|---|---|---|---|---|---|---|---|
| 0 | catboost_cqr | False | 23 | 0.969 | 0.651 | 0.962 | 39.938 | 6.970 |
| 0 | catboost_cqr | True | 23 | 0.974 | 0.662 | 0.952 | 40.700 | 6.842 |
| 0 | tabicl_cqr | False | 23 | 0.982 | 0.858 | 0.981 | 48.536 | 7.003 |
| 0 | tabicl_cqr | True | 23 | 0.987 | 0.855 | 0.985 | 49.199 | 7.007 |
| 0 | tabicl_raw | False | 23 | 0.868 | 0.686 | 0.835 | 37.773 | 6.775 |
| 0 | tabicl_raw | True | 23 | 0.901 | 0.745 | 0.852 | 36.945 | 6.887 |
| 30 | catboost_cqr | False | 5 | 1.000 | 0.947 | 1.000 | 26.622 | 3.625 |
| 30 | catboost_cqr | True | 5 | 1.000 | 0.947 | 1.000 | 28.228 | 3.651 |
| 30 | tabicl_cqr | False | 5 | 1.000 | 0.947 | 1.000 | 32.344 | 4.059 |
| 30 | tabicl_cqr | True | 5 | 1.000 | 0.974 | 1.000 | 33.108 | 3.915 |
| 30 | tabicl_raw | False | 5 | 0.814 | 0.469 | 0.859 | 10.204 | 3.124 |
| 30 | tabicl_raw | True | 5 | 0.860 | 0.510 | 0.880 | 9.394 | 3.097 |
| 200 | catboost_cqr | False | 18 | 0.923 | 0.726 | 0.815 | 38.749 | 7.116 |
| 200 | catboost_cqr | True | 18 | 0.945 | 0.721 | 0.833 | 39.623 | 7.231 |
| 200 | tabicl_cqr | False | 18 | 0.977 | 0.864 | 0.970 | 50.017 | 7.220 |
| 200 | tabicl_cqr | True | 18 | 0.981 | 0.855 | 0.970 | 48.478 | 7.243 |
| 200 | tabicl_raw | False | 18 | 0.862 | 0.590 | 0.818 | 28.861 | 6.973 |
| 200 | tabicl_raw | True | 18 | 0.855 | 0.664 | 0.795 | 27.869 | 6.816 |

## E4: green light = automatic decision, cut chosen on the calibration window for <= 5 % error (upper 95 % Clopper-Pearson bound)

| target | n | method | use_sp | rule | devices | auto_rate | err_auto | err_auto_worst_device | worst_sp_err | aurc |
|---|---|---|---|---|---|---|---|---|---|---|
| y_needs_part | 0 | base_sp | True | global | 23 | 0.884 | 0.052 | 1.000 | 0.122 | 0.019 |
| y_needs_part | 0 | base_sp | True | mondrian_sp | 23 | 0.255 | 0.000 | 0.077 | 0.000 | 0.019 |
| y_needs_part | 0 | catboost_pooled | False | global | 23 | 0.891 | 0.188 | 0.492 | 0.644 | 0.182 |
| y_needs_part | 0 | catboost_pooled | False | mondrian_sp | 23 | 0.296 | 0.000 | 0.167 | 0.000 | 0.182 |
| y_needs_part | 0 | catboost_pooled | True | global | 23 | 0.984 | 0.062 | 1.000 | 0.138 | 0.015 |
| y_needs_part | 0 | catboost_pooled | True | mondrian_sp | 23 | 0.326 | 0.000 | 0.053 | 0.000 | 0.015 |
| y_needs_part | 0 | tabicl_transfer | False | global | 23 | 0.781 | 0.186 | 0.400 | 0.502 | 0.170 |
| y_needs_part | 0 | tabicl_transfer | False | mondrian_sp | 23 | 0.270 | 0.000 | 0.516 | 0.000 | 0.170 |
| y_needs_part | 0 | tabicl_transfer | True | global | 23 | 0.765 | 0.031 | 0.417 | 0.105 | 0.020 |
| y_needs_part | 0 | tabicl_transfer | True | mondrian_sp | 23 | 0.163 | 0.000 | 0.293 | 0.000 | 0.020 |
| y_needs_part | 30 | base_sp | True | global | 5 | 0.143 | 0.143 | 1.000 | nan | 0.343 |
| y_needs_part | 30 | base_sp | True | mondrian_sp | 5 | 0.053 | 0.000 | 0.071 | nan | 0.343 |
| y_needs_part | 30 | catboost_pooled | False | global | 5 | 0.302 | 0.125 | 0.205 | nan | 0.221 |
| y_needs_part | 30 | catboost_pooled | False | mondrian_sp | 5 | 0.158 | 0.000 | 0.167 | nan | 0.221 |
| y_needs_part | 30 | catboost_pooled | True | global | 5 | 0.442 | 0.190 | 0.417 | 0.400 | 0.207 |
| y_needs_part | 30 | catboost_pooled | True | mondrian_sp | 5 | 0.158 | 0.000 | 0.036 | nan | 0.207 |
| y_needs_part | 30 | tabicl_transfer | False | global | 5 | 0.211 | 0.146 | 0.210 | 0.345 | 0.217 |
| y_needs_part | 30 | tabicl_transfer | False | mondrian_sp | 5 | 0.132 | 0.000 | 0.200 | nan | 0.217 |
| y_needs_part | 30 | tabicl_transfer | True | global | 5 | 0.449 | 0.267 | 0.364 | 0.439 | 0.226 |
| y_needs_part | 30 | tabicl_transfer | True | mondrian_sp | 5 | 0.102 | 0.000 | 0.037 | nan | 0.226 |
| y_needs_part | 50 | base_sp | True | global | 18 | 0.920 | 0.028 | 0.170 | 0.121 | 0.011 |
| y_needs_part | 50 | base_sp | True | mondrian_sp | 18 | 0.294 | 0.000 | 0.077 | 0.000 | 0.011 |
| y_needs_part | 50 | catboost_pooled | False | global | 18 | 0.911 | 0.188 | 0.452 | 0.672 | 0.173 |
| y_needs_part | 50 | catboost_pooled | False | mondrian_sp | 18 | 0.321 | 0.000 | 0.197 | 0.000 | 0.173 |
| y_needs_part | 50 | catboost_pooled | True | global | 18 | 0.997 | 0.037 | 0.178 | 0.121 | 0.011 |
| y_needs_part | 50 | catboost_pooled | True | mondrian_sp | 18 | 0.385 | 0.000 | 0.052 | 0.000 | 0.011 |
| y_needs_part | 50 | tabicl_transfer | False | global | 18 | 0.691 | 0.192 | 0.335 | 0.549 | 0.189 |
| y_needs_part | 50 | tabicl_transfer | False | mondrian_sp | 18 | 0.166 | 0.000 | 0.309 | 0.000 | 0.189 |
| y_needs_part | 50 | tabicl_transfer | True | global | 18 | 0.894 | 0.023 | 0.159 | 0.076 | 0.012 |
| y_needs_part | 50 | tabicl_transfer | True | mondrian_sp | 18 | 0.212 | 0.000 | 0.059 | 0.000 | 0.012 |
| y_sla_miss | 0 | base_sp | True | global | 23 | 0.000 | 0.167 | 0.333 | 0.208 | 0.233 |
| y_sla_miss | 0 | base_sp | True | mondrian_sp | 23 | 0.000 | 0.000 | 0.728 | 0.273 | 0.233 |
| y_sla_miss | 0 | catboost_pooled | False | global | 23 | 0.000 | nan | nan | nan | 0.260 |
| y_sla_miss | 0 | catboost_pooled | False | mondrian_sp | 23 | 0.000 | 0.300 | 1.000 | 0.140 | 0.260 |
| y_sla_miss | 0 | catboost_pooled | True | global | 23 | 0.000 | 0.000 | 0.000 | nan | 0.226 |
| y_sla_miss | 0 | catboost_pooled | True | mondrian_sp | 23 | 0.000 | 0.135 | 0.182 | 0.135 | 0.226 |
| y_sla_miss | 0 | tabicl_transfer | False | global | 23 | 0.000 | 0.143 | 0.286 | nan | 0.312 |
| y_sla_miss | 0 | tabicl_transfer | False | mondrian_sp | 23 | 0.000 | 0.357 | 1.000 | 0.429 | 0.312 |
| y_sla_miss | 0 | tabicl_transfer | True | global | 23 | 0.000 | 0.500 | 1.000 | nan | 0.243 |
| y_sla_miss | 0 | tabicl_transfer | True | mondrian_sp | 23 | 0.000 | 0.165 | 1.000 | 0.115 | 0.243 |
| y_sla_miss | 30 | base_sp | True | global | 5 | 0.061 | 0.167 | 0.333 | nan | 0.491 |
| y_sla_miss | 30 | base_sp | True | mondrian_sp | 5 | 0.041 | 0.000 | 0.000 | nan | 0.491 |
| y_sla_miss | 30 | catboost_pooled | False | global | 5 | 0.000 | nan | nan | nan | 0.355 |
| y_sla_miss | 30 | catboost_pooled | False | mondrian_sp | 5 | 0.000 | 1.000 | 1.000 | nan | 0.355 |
| y_sla_miss | 30 | catboost_pooled | True | global | 5 | 0.026 | 0.000 | 0.333 | nan | 0.265 |
| y_sla_miss | 30 | catboost_pooled | True | mondrian_sp | 5 | 0.000 | 0.000 | 0.000 | nan | 0.265 |
| y_sla_miss | 30 | tabicl_transfer | False | global | 5 | 0.000 | nan | nan | nan | 0.311 |
| y_sla_miss | 30 | tabicl_transfer | False | mondrian_sp | 5 | 0.000 | 1.000 | 1.000 | nan | 0.311 |
| y_sla_miss | 30 | tabicl_transfer | True | global | 5 | 0.000 | nan | nan | nan | 0.337 |
| y_sla_miss | 30 | tabicl_transfer | True | mondrian_sp | 5 | 0.000 | nan | nan | nan | 0.337 |
| y_sla_miss | 50 | base_sp | True | global | 18 | 0.000 | 0.140 | 0.198 | 0.208 | 0.216 |
| y_sla_miss | 50 | base_sp | True | mondrian_sp | 18 | 0.000 | 0.135 | 0.273 | 0.208 | 0.216 |
| y_sla_miss | 50 | catboost_pooled | False | global | 18 | 0.000 | nan | nan | nan | 0.238 |
| y_sla_miss | 50 | catboost_pooled | False | mondrian_sp | 18 | 0.000 | 0.205 | 0.250 | 0.161 | 0.238 |
| y_sla_miss | 50 | catboost_pooled | True | global | 18 | 0.000 | 0.600 | 0.600 | nan | 0.217 |
| y_sla_miss | 50 | catboost_pooled | True | mondrian_sp | 18 | 0.000 | 0.200 | 0.600 | 0.130 | 0.217 |
| y_sla_miss | 50 | tabicl_transfer | False | global | 18 | 0.000 | nan | nan | nan | 0.244 |
| y_sla_miss | 50 | tabicl_transfer | False | mondrian_sp | 18 | 0.000 | 0.176 | 0.176 | 0.176 | 0.244 |
| y_sla_miss | 50 | tabicl_transfer | True | global | 18 | 0.000 | 0.500 | 0.500 | nan | 0.213 |
| y_sla_miss | 50 | tabicl_transfer | True | mondrian_sp | 18 | 0.000 | 0.120 | 0.120 | 0.120 | 0.213 |

## E6: green light under drift, static cut vs. online-tracked cut (ACI-style, delayed labels; late = second half of the test window)

| target | method | use_sp | rule | devices | auto_rate | err_auto | err_auto_late | err_late_worst | devices_late_over_5pct | auto_rate_late |
|---|---|---|---|---|---|---|---|---|---|---|
| y_needs_part | catboost_pooled | False | online_g0.01 | 23 | 0.447 | 0.181 | 0.177 | 0.400 | 19 | 0.291 |
| y_needs_part | catboost_pooled | False | online_g0.05 | 23 | 0.424 | 0.176 | 0.167 | 0.500 | 18 | 0.315 |
| y_needs_part | catboost_pooled | False | static | 23 | 0.891 | 0.188 | 0.198 | 0.563 | 21 | 0.883 |
| y_needs_part | catboost_pooled | True | online_g0.01 | 23 | 0.961 | 0.052 | 0.048 | 0.455 | 11 | 0.968 |
| y_needs_part | catboost_pooled | True | online_g0.05 | 23 | 0.931 | 0.050 | 0.038 | 0.286 | 7 | 0.941 |
| y_needs_part | catboost_pooled | True | static | 23 | 0.984 | 0.062 | 0.053 | 1.000 | 14 | 0.980 |
| y_needs_part | tabicl_transfer | False | online_g0.01 | 23 | 0.410 | 0.183 | 0.215 | 0.500 | 20 | 0.198 |
| y_needs_part | tabicl_transfer | False | online_g0.05 | 23 | 0.249 | 0.126 | 0.118 | 0.391 | 15 | 0.105 |
| y_needs_part | tabicl_transfer | False | static | 23 | 0.781 | 0.186 | 0.224 | 0.512 | 21 | 0.835 |
| y_needs_part | tabicl_transfer | True | online_g0.01 | 23 | 0.786 | 0.030 | 0.023 | 1.000 | 10 | 0.732 |
| y_needs_part | tabicl_transfer | True | online_g0.05 | 23 | 0.763 | 0.030 | 0.013 | 0.099 | 2 | 0.684 |
| y_needs_part | tabicl_transfer | True | static | 23 | 0.765 | 0.031 | 0.023 | 0.438 | 9 | 0.699 |
| y_sla_miss | catboost_pooled | False | online_g0.01 | 23 | 0.000 | 0.048 | 0.055 | 0.667 | 5 | 0.000 |
| y_sla_miss | catboost_pooled | False | online_g0.05 | 23 | 0.027 | 0.102 | 0.092 | 0.333 | 10 | 0.036 |
| y_sla_miss | catboost_pooled | False | static | 23 | 0.000 | nan | nan | nan | 0 | 0.000 |
| y_sla_miss | catboost_pooled | True | online_g0.01 | 23 | 0.000 | 0.027 | 0.030 | 1.000 | 2 | 0.000 |
| y_sla_miss | catboost_pooled | True | online_g0.05 | 23 | 0.020 | 0.057 | 0.041 | 0.667 | 2 | 0.013 |
| y_sla_miss | catboost_pooled | True | static | 23 | 0.000 | 0.000 | nan | nan | 0 | 0.000 |
| y_sla_miss | tabicl_transfer | False | online_g0.01 | 23 | 0.000 | 0.250 | nan | nan | 0 | 0.000 |
| y_sla_miss | tabicl_transfer | False | online_g0.05 | 23 | 0.000 | 0.225 | 0.000 | 0.000 | 0 | 0.000 |
| y_sla_miss | tabicl_transfer | False | static | 23 | 0.000 | 0.143 | 0.000 | 0.000 | 0 | 0.000 |
| y_sla_miss | tabicl_transfer | True | online_g0.01 | 23 | 0.000 | 0.250 | 0.000 | 0.000 | 0 | 0.000 |
| y_sla_miss | tabicl_transfer | True | online_g0.05 | 23 | 0.000 | 0.167 | 0.000 | 0.000 | 0 | 0.000 |
| y_sla_miss | tabicl_transfer | True | static | 23 | 0.000 | 0.500 | nan | nan | 0 | 0.000 |
