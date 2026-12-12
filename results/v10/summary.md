# v10: do photos beat intake rules? (TudoBonus refurbished appliances)

2160 photo units (mean of DINOv2-small embeddings over ~4-6 photos), 23066 labelled units in total (rule and tab_all also use units without photos). Targets: y_excellent = grade Excellent, y_good = lowest grade Good. new_sku AUC is on pooled out-of-fold predictions.

| target | split | method | auc | within_type_auc | n_train | n_pool | n_test | pos |
|---|---|---|---|---|---|---|---|---|
| y_excellent | new_sku | tabicl\|tab | 0.763 | 0.493 | 1728 | 19500 | 2160 | 0.257 |
| y_excellent | new_sku | rule | 0.766 | 0.470 | 1728 | 19500 | 2160 | 0.257 |
| y_excellent | new_sku | catboost\|tab | 0.781 | 0.578 | 1728 | 19500 | 2160 | 0.257 |
| y_excellent | new_sku | catboost\|tab_all | 0.788 | 0.602 | 1728 | 19500 | 2160 | 0.257 |
| y_excellent | new_sku | catboost\|tab+img | 0.805 | 0.630 | 1728 | 19500 | 2160 | 0.257 |
| y_excellent | new_sku | img_only | 0.807 | 0.736 | 1728 | 19500 | 2160 | 0.257 |
| y_excellent | new_sku | tabicl\|tab+img | 0.817 | 0.683 | 1728 | 19500 | 2160 | 0.257 |
| y_excellent | time | rule | 0.648 | 0.503 | 1512 | 6483 | 648 | 0.278 |
| y_excellent | time | catboost\|tab | 0.704 | 0.491 | 1512 | 6483 | 648 | 0.278 |
| y_excellent | time | catboost\|tab_all | 0.705 | 0.575 | 1512 | 6483 | 648 | 0.278 |
| y_excellent | time | tabicl\|tab | 0.742 | 0.614 | 1512 | 6483 | 648 | 0.278 |
| y_excellent | time | catboost\|tab+img | 0.758 | 0.637 | 1512 | 6483 | 648 | 0.278 |
| y_excellent | time | tabicl\|tab+img | 0.772 | 0.704 | 1512 | 6483 | 648 | 0.278 |
| y_excellent | time | img_only | 0.776 | 0.673 | 1512 | 6483 | 648 | 0.278 |
| y_good | new_sku | rule | 0.604 | 0.463 | 1728 | 19500 | 2160 | 0.238 |
| y_good | new_sku | catboost\|tab_all | 0.604 | 0.501 | 1728 | 19500 | 2160 | 0.238 |
| y_good | new_sku | tabicl\|tab | 0.644 | 0.524 | 1728 | 19500 | 2160 | 0.238 |
| y_good | new_sku | catboost\|tab | 0.655 | 0.563 | 1728 | 19500 | 2160 | 0.238 |
| y_good | new_sku | img_only | 0.748 | 0.662 | 1728 | 19500 | 2160 | 0.238 |
| y_good | new_sku | catboost\|tab+img | 0.759 | 0.646 | 1728 | 19500 | 2160 | 0.238 |
| y_good | new_sku | tabicl\|tab+img | 0.793 | 0.689 | 1728 | 19500 | 2160 | 0.238 |
| y_good | time | rule | 0.462 | 0.525 | 1512 | 6483 | 648 | 0.265 |
| y_good | time | tabicl\|tab | 0.608 | 0.611 | 1512 | 6483 | 648 | 0.265 |
| y_good | time | catboost\|tab | 0.621 | 0.571 | 1512 | 6483 | 648 | 0.265 |
| y_good | time | catboost\|tab_all | 0.655 | 0.638 | 1512 | 6483 | 648 | 0.265 |
| y_good | time | catboost\|tab+img | 0.682 | 0.680 | 1512 | 6483 | 648 | 0.265 |
| y_good | time | img_only | 0.713 | 0.740 | 1512 | 6483 | 648 | 0.265 |
| y_good | time | tabicl\|tab+img | 0.716 | 0.735 | 1512 | 6483 | 648 | 0.265 |

## Paired AUC differences (95 % case-bootstrap CI)

| target | split | pair | diff | lo | hi |
|---|---|---|---|---|---|
| y_excellent | time | photos + metadata vs rule | 0.109 | 0.070 | 0.146 |
| y_excellent | time | photos + metadata vs metadata (all units) | 0.053 | 0.025 | 0.079 |
| y_excellent | time | image value (CatBoost) | 0.053 | 0.028 | 0.078 |
| y_excellent | time | image value (TabICL) | 0.029 | 0.006 | 0.052 |
| y_excellent | time | photos only vs rule | 0.128 | 0.082 | 0.171 |
| y_excellent | new_sku | photos + metadata vs rule | 0.039 | 0.023 | 0.057 |
| y_excellent | new_sku | photos + metadata vs metadata (all units) | 0.017 | 0.001 | 0.033 |
| y_excellent | new_sku | image value (CatBoost) | 0.025 | 0.011 | 0.039 |
| y_excellent | new_sku | image value (TabICL) | 0.054 | 0.040 | 0.069 |
| y_excellent | new_sku | photos only vs rule | 0.041 | 0.020 | 0.065 |
| y_good | time | photos + metadata vs rule | 0.220 | 0.160 | 0.274 |
| y_good | time | photos + metadata vs metadata (all units) | 0.027 | -0.021 | 0.077 |
| y_good | time | image value (CatBoost) | 0.061 | 0.007 | 0.116 |
| y_good | time | image value (TabICL) | 0.108 | 0.047 | 0.164 |
| y_good | time | photos only vs rule | 0.250 | 0.182 | 0.306 |
| y_good | new_sku | photos + metadata vs rule | 0.156 | 0.127 | 0.185 |
| y_good | new_sku | photos + metadata vs metadata (all units) | 0.155 | 0.126 | 0.189 |
| y_good | new_sku | image value (CatBoost) | 0.104 | 0.079 | 0.131 |
| y_good | new_sku | image value (TabICL) | 0.149 | 0.124 | 0.172 |
| y_good | new_sku | photos only vs rule | 0.144 | 0.113 | 0.173 |
