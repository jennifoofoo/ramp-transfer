# v15: DINOv2 Patch-Level Few-Shot Anomaly Detection + Cross-Category Transfer (MVTec AD)

## Exp A: Zero-Shot Defect Detection (mean ROC-AUC over 8 unseen MVTec categories)

| k_ref | global_cls_knn | patch_max_unsup | patch_top5_unsup | catboost_loco_m0 | tabicl_loco_m0 |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.8149 | 0.8559 | 0.9137 | 0.8884 | 0.8899 |
| 2 | 0.8266 | 0.9205 | 0.9479 | 0.9067 | 0.9094 |
| 4 | 0.8382 | 0.9237 | 0.951 | 0.9078 | 0.9237 |
| 8 | 0.8663 | 0.928 | 0.9528 | 0.9167 | 0.9236 |
| 16 | 0.8844 | 0.9413 | 0.9642 | 0.9288 | 0.9329 |

### Per-category ROC-AUC at k_ref = 4 (0 defect photos of target category)

| category | global_cls_knn | patch_max_unsup | patch_top5_unsup | catboost_loco_m0 | tabicl_loco_m0 |
| --- | --- | --- | --- | --- | --- |
| bottle | 0.9754 | 1.0 | 1.0 | 1.0 | 1.0 |
| cable | 0.6919 | 0.8334 | 0.8874 | 0.8437 | 0.851 |
| hazelnut | 0.8054 | 0.9507 | 0.9864 | 0.9861 | 0.9932 |
| metal_nut | 0.7796 | 0.9761 | 0.9888 | 0.9839 | 0.9917 |
| pill | 0.7984 | 0.8901 | 0.9392 | 0.9313 | 0.9193 |
| transistor | 0.805 | 0.8017 | 0.8642 | 0.745 | 0.7754 |
| wood | 0.8746 | 0.9667 | 0.9675 | 0.9079 | 0.9211 |
| zipper | 0.9753 | 0.9709 | 0.9745 | 0.8645 | 0.938 |

## Exp B: Few-Shot Labeled Target Photos at k_ref = 4 (mean ROC-AUC over 8 categories x 5 seeds)

| m | global_tabicl_target | patch_tabicl_target | patch_top5_unsup | patch_catboost_loco | patch_tabicl_loco |
| --- | --- | --- | --- | --- | --- |
| 4 | 0.7246 | 0.9252 | 0.9497 | 0.9107 | 0.9265 |
| 8 | 0.8038 | 0.9296 | 0.9508 | 0.9075 | 0.9268 |
