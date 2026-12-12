# v11: do reporter photos predict a wasted crew trip? (SF 311 street cleaning 2025)

10000 requests with a downloaded photo (DINOv2-small embedding), 112464 labelled requests in total (rule and tab_all also use requests without a downloaded photo). within_detail_auc = mean AUC inside a request detail (e.g. 'Bulky Items'). new_area AUC is on pooled out-of-fold predictions.

| split | method | auc | within_detail_auc | n_train | n_pool | n_test | pos |
|---|---|---|---|---|---|---|---|
| new_area | img_only | 0.517 | 0.571 | 8000 | 89973 | 10000 | 0.538 |
| new_area | rule | 0.547 | 0.457 | 8000 | 89973 | 10000 | 0.538 |
| new_area | tabicl\|tab | 0.624 | 0.496 | 8000 | 89973 | 10000 | 0.538 |
| new_area | tabicl\|tab+img | 0.628 | 0.549 | 8000 | 89973 | 10000 | 0.538 |
| new_area | catboost\|tab+img | 0.630 | 0.521 | 8000 | 89973 | 10000 | 0.538 |
| new_area | catboost\|tab | 0.631 | 0.529 | 8000 | 89973 | 10000 | 0.538 |
| new_area | catboost\|tab_all | 0.658 | 0.586 | 8000 | 89973 | 10000 | 0.538 |
| time | img_only | 0.518 | 0.555 | 6646 | 65331 | 3000 | 0.512 |
| time | rule | 0.642 | 0.605 | 6646 | 65331 | 3000 | 0.512 |
| time | catboost\|tab+img | 0.692 | 0.679 | 6646 | 65331 | 3000 | 0.512 |
| time | catboost\|tab | 0.695 | 0.709 | 6646 | 65331 | 3000 | 0.512 |
| time | tabicl\|tab | 0.695 | 0.685 | 6646 | 65331 | 3000 | 0.512 |
| time | tabicl\|tab+img | 0.701 | 0.680 | 6646 | 65331 | 3000 | 0.512 |
| time | catboost\|tab_all | 0.701 | 0.709 | 6646 | 65331 | 3000 | 0.512 |

## Paired AUC differences (95 % case-bootstrap CI)

| split | pair | diff | lo | hi |
|---|---|---|---|---|
| time | photo + intake vs rule | 0.050 | 0.033 | 0.065 |
| time | photo + intake vs intake (all requests) | -0.009 | -0.024 | 0.003 |
| time | image value (CatBoost) | -0.003 | -0.015 | 0.008 |
| time | image value (TabICL) | 0.006 | -0.002 | 0.013 |
| time | photo only vs rule | -0.125 | -0.152 | -0.099 |
| new_area | photo + intake vs rule | 0.083 | 0.070 | 0.097 |
| new_area | photo + intake vs intake (all requests) | -0.028 | -0.039 | -0.018 |
| new_area | image value (CatBoost) | -0.000 | -0.009 | 0.009 |
| new_area | image value (TabICL) | 0.004 | -0.001 | 0.009 |
| new_area | photo only vs rule | -0.029 | -0.045 | -0.013 |
