# v14: Few-Shot In-Context World Model (DINOv2 + TabICL)

## Exp 1: Few-Shot World Model from Scratch (mean position error, lower = better)

| n | persistence | ridge | mlp | catboost | gp | tabicl |
| --- | --- | --- | --- | --- | --- | --- |
| 5 | 0.1969 | 0.3787 | 0.6349 | 0.3605 | 0.3818 | 0.3712 |
| 10 | 0.1969 | 0.4187 | 0.7407 | 0.3806 | 0.3568 | 0.3099 |
| 20 | 0.1969 | 0.2155 | 0.3257 | 0.2978 | 0.2512 | 0.1983 |
| 40 | 0.1969 | 0.1656 | 0.2758 | 0.2416 | 0.1506 | 0.1483 |
| 80 | 0.1969 | 0.1506 | 0.2512 | 0.1826 | 0.1185 | 0.1065 |

### Exp 1b: 80% interval coverage (TabICL vs GP)

| n | gp | tabicl |
| --- | --- | --- |
| 5 | 0.461 | 0.564 |
| 10 | 0.378 | 0.667 |
| 20 | 0.367 | 0.642 |
| 40 | 0.536 | 0.664 |
| 80 | 0.608 | 0.733 |

### Exp 1c: DINOv2 Global (CLS+mean) vs Spatial (2x2 patches)

| n | method | global | spatial |
| --- | --- | --- | --- |
| 10 | catboost | 0.3891 | 0.3578 |
| 10 | mlp | 0.4902 | 0.5179 |
| 10 | tabicl | 0.3169 | 0.2961 |
| 40 | catboost | 0.2778 | 0.2367 |
| 40 | mlp | 0.2815 | 0.2943 |
| 40 | tabicl | 0.1481 | 0.1441 |
| 80 | catboost | 0.2212 | 0.1826 |
| 80 | mlp | 0.2687 | 0.2512 |
| 80 | tabicl | 0.1015 | 0.1065 |

## Exp 2: Physics-Shift Transfer (4 source worlds -> unseen target world)

| n | mlp_pooled | catboost_pooled | catboost_weighted | tabicl_target | tabicl_transfer |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.2279 | 0.1494 | 0.1494 |  | 0.1382 |
| 3 | 0.4497 | 0.1574 | 0.1787 | 0.3914 | 0.1459 |
| 5 | 0.3488 | 0.1535 | 0.1656 | 0.3322 | 0.1265 |
| 10 | 0.3006 | 0.156 | 0.1652 | 0.286 | 0.1255 |
| 20 | 0.2427 | 0.149 | 0.156 | 0.1916 | 0.1145 |
| 40 | 0.2101 | 0.1411 | 0.142 | 0.1394 | 0.1 |

## Exp 3: 5-step Open-Loop Latent Rollout Error (heavy_slate)

| horizon | catboost | mlp | ridge | tabicl |
| --- | --- | --- | --- | --- |
| 1 | 0.1538 | 0.1452 | 0.1464 | 0.1487 |
| 2 | 0.1565 | 0.1461 | 0.1642 | 0.1708 |
| 3 | 0.1871 | 0.1801 | 0.1995 | 0.245 |
| 4 | 0.1684 | 0.1972 | 0.231 | 0.2161 |
| 5 | 0.2388 | 0.2397 | 0.2665 | 0.2428 |

TabICL mean latent uncertainty growth over horizon h=1..5: h1=4.454, h2=7.704, h3=10.801, h4=12.933, h5=14.967
