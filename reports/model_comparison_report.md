# Model Comparison Report

**Best Model:** logistic_regression

## Summary Metrics

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Avg Precision | Brier Score |
|-------|----------|-----------|--------|-----|---------|---------------|-------------|
| logistic_regression | 0.7509 | 0.5200 | 0.7995 | 0.6301 | 0.8473 | 0.6597 | 0.1637 |
| random_forest | 0.7551 | 0.5260 | 0.7834 | 0.6294 | 0.8451 | 0.6562 | 0.1590 |
| hist_gradient_boosting | 0.7466 | 0.5148 | 0.7888 | 0.6230 | 0.8434 | 0.6542 | 0.1642 |
| xgboost | 0.8070 | 0.6747 | 0.5267 | 0.5916 | 0.8448 | 0.6553 | 0.1359 |
| lightgbm | 0.7431 | 0.5103 | 0.7914 | 0.6205 | 0.8423 | 0.6478 | 0.1656 |
| logistic_regression_calibrated | 0.8070 | 0.6645 | 0.5508 | 0.6023 | 0.8472 | 0.6573 | 0.1353 |

## logistic_regression

### Confusion Matrix
```
[[759 276]
 [75 299]]
```

### Classification Report
| Class | Precision | Recall | F1 | Support |
|-------|-----------|--------|-----|---------|
| 0 | 0.9101 | 0.7333 | 0.8122 | 1035.0 |
| 1 | 0.5200 | 0.7995 | 0.6301 | 374.0 |

**Macro Avg:** 0.7150 / 0.7664 / 0.7212
**Weighted Avg:** 0.8065 / 0.7509 / 0.7639

### Optimal Thresholds
- **By Cost (FP=1.0, FN=5.0):** 0.330 (Cost: 582)
- **By F1:** 0.630 (F1: 0.6339)
- **By Youden's J:** 0.510 (J: 0.5352)

## random_forest

### Confusion Matrix
```
[[771 264]
 [81 293]]
```

### Classification Report
| Class | Precision | Recall | F1 | Support |
|-------|-----------|--------|-----|---------|
| 0 | 0.9049 | 0.7449 | 0.8172 | 1035.0 |
| 1 | 0.5260 | 0.7834 | 0.6294 | 374.0 |

**Macro Avg:** 0.7155 / 0.7642 / 0.7233
**Weighted Avg:** 0.8044 / 0.7551 / 0.7673

### Optimal Thresholds
- **By Cost (FP=1.0, FN=5.0):** 0.300 (Cost: 589)
- **By F1:** 0.550 (F1: 0.6350)
- **By Youden's J:** 0.420 (J: 0.5452)

## hist_gradient_boosting

### Confusion Matrix
```
[[757 278]
 [79 295]]
```

### Classification Report
| Class | Precision | Recall | F1 | Support |
|-------|-----------|--------|-----|---------|
| 0 | 0.9055 | 0.7314 | 0.8092 | 1035.0 |
| 1 | 0.5148 | 0.7888 | 0.6230 | 374.0 |

**Macro Avg:** 0.7102 / 0.7601 / 0.7161
**Weighted Avg:** 0.8018 / 0.7466 / 0.7598

### Optimal Thresholds
- **By Cost (FP=1.0, FN=5.0):** 0.360 (Cost: 615)
- **By F1:** 0.570 (F1: 0.6346)
- **By Youden's J:** 0.560 (J: 0.5284)

## xgboost

### Confusion Matrix
```
[[940 95]
 [177 197]]
```

### Classification Report
| Class | Precision | Recall | F1 | Support |
|-------|-----------|--------|-----|---------|
| 0 | 0.8415 | 0.9082 | 0.8736 | 1035.0 |
| 1 | 0.6747 | 0.5267 | 0.5916 | 374.0 |

**Macro Avg:** 0.7581 / 0.7175 / 0.7326
**Weighted Avg:** 0.7972 / 0.8070 / 0.7987

### Optimal Thresholds
- **By Cost (FP=1.0, FN=5.0):** 0.130 (Cost: 611)
- **By F1:** 0.350 (F1: 0.6401)
- **By Youden's J:** 0.350 (J: 0.5309)

## lightgbm

### Confusion Matrix
```
[[751 284]
 [78 296]]
```

### Classification Report
| Class | Precision | Recall | F1 | Support |
|-------|-----------|--------|-----|---------|
| 0 | 0.9059 | 0.7256 | 0.8058 | 1035.0 |
| 1 | 0.5103 | 0.7914 | 0.6205 | 374.0 |

**Macro Avg:** 0.7081 / 0.7585 / 0.7132
**Weighted Avg:** 0.8009 / 0.7431 / 0.7566

### Optimal Thresholds
- **By Cost (FP=1.0, FN=5.0):** 0.320 (Cost: 609)
- **By F1:** 0.550 (F1: 0.6373)
- **By Youden's J:** 0.550 (J: 0.5370)

## logistic_regression_calibrated

### Confusion Matrix
```
[[931 104]
 [168 206]]
```

### Classification Report
| Class | Precision | Recall | F1 | Support |
|-------|-----------|--------|-----|---------|
| 0 | 0.8471 | 0.8995 | 0.8725 | 1035.0 |
| 1 | 0.6645 | 0.5508 | 0.6023 | 374.0 |

**Macro Avg:** 0.7558 / 0.7252 / 0.7374
**Weighted Avg:** 0.7987 / 0.8070 / 0.8008

### Optimal Thresholds
- **By Cost (FP=1.0, FN=5.0):** 0.120 (Cost: 587)
- **By F1:** 0.390 (F1: 0.6312)
- **By Youden's J:** 0.270 (J: 0.5329)
