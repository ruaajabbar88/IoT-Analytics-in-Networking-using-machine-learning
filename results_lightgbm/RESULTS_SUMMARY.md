# Results summary (generated automatically by run_all.py)

Gradient boosting used: **LightGBM**, SMOTE: imbalanced-learn.

## Data cleaning

- rows_raw: 625,783
- rows_with_nan_or_inf_removed: 368
- duplicate_rows_removed: 429,555
- rows_with_identical_features_different_label: 60,077
- rows_final: 195,860
- n_features: 67
- identifier columns dropped: Flow_ID, Src_IP, Dst_IP, Timestamp
- port columns dropped: Src_Port, Dst_Port
- ambiguous_rows_per_task: binary=3956, category=17646, subcategory=60077
- accuracy_ceiling_after_dedup: binary=0.9943, category=0.9561, subcategory=0.7955
- constant columns dropped: Fwd_PSH_Flags, Fwd_URG_Flags, Fwd_Byts/b_Avg, Fwd_Pkts/b_Avg, Fwd_Blk_Rate_Avg, Bwd_Byts/b_Avg, Bwd_Pkts/b_Avg, Bwd_Blk_Rate_Avg, Init_Fwd_Win_Byts, Fwd_Seg_Size_Min

## Hold-out test results - binary task

| Model | Accuracy | Precision_macro | Recall_macro | F1_macro | MCC | ROC_AUC | False_Alarm_Rate | Train_time_s | Inference_ms_per_1k | Model_size_KB |
|---|---|---|---|---|---|---|---|---|---|---|
| LightGBM | 98.76% | 98.21% | 96.48% | 97.32% | 0.9467 | 99.67% | 6.67% | 24.3550 | 20.5380 | 2056.9893 |
| DecisionTree | 98.46% | 97.07% | 96.37% | 96.72% | 0.9344 | 96.41% | 6.50% | 7.6289 | 0.4540 | 552.2256 |
| RandomForest | 98.38% | 97.03% | 96.07% | 96.54% | 0.9310 | 98.85% | 7.13% | 49.7997 | 8.5847 | 56279.3750 |
| MLP | 98.20% | 96.71% | 95.60% | 96.14% | 0.9230 | 99.33% | 7.98% | 445.1832 | 19.6902 | 210.1572 |
| KNN | 97.19% | 93.30% | 95.11% | 94.18% | 0.8840 | 97.99% | 7.76% | 3.3520 | 518.6841 | 13478.9941 |
| LogisticRegression | 91.61% | 81.14% | 88.50% | 84.17% | 0.6925 | 95.63% | 15.78% | 22.0016 | 1.1873 | 3.0088 |
| GaussianNB | 64.30% | 63.70% | 78.99% | 58.59% | 0.3987 | 79.11% | 0.77% | 5.0288 | 1.8785 | 4.4512 |

### Cross-validation - binary task

| Model | Accuracy (mean ± std) | Macro-F1 (mean ± std) |
|---|---|---|
| LightGBM | 98.45 ± 0.11 | 96.69 ± 0.23 |
| RandomForest | 98.28 ± 0.09 | 96.33 ± 0.20 |
| DecisionTree | 97.96 ± 0.09 | 95.72 ± 0.17 |
| MLP | 97.59 ± 0.36 | 94.92 ± 0.66 |
| KNN | 97.25 ± 0.12 | 94.26 ± 0.24 |
| LogisticRegression | 90.42 ± 0.32 | 82.95 ± 0.54 |
| GaussianNB | 63.73 ± 0.26 | 58.14 ± 0.20 |

## Hold-out test results - category task

| Model | Accuracy | Precision_macro | Recall_macro | F1_macro | MCC | ROC_AUC | False_Alarm_Rate | Train_time_s | Inference_ms_per_1k | Model_size_KB |
|---|---|---|---|---|---|---|---|---|---|---|
| LightGBM | 89.13% | 77.56% | 78.03% | 77.69% | 0.8049 | 97.70% | 6.91% | 103.1748 | 150.9322 | 10067.7041 |
| MLP | 83.20% | 73.81% | 83.11% | 75.78% | 0.7443 | 96.82% | 9.20% | 701.3135 | 16.8308 | 213.2305 |
| KNN | 83.54% | 72.90% | 80.14% | 74.61% | 0.7391 | 93.75% | 9.91% | 9.0623 | 519.6331 | 13478.7480 |
| RandomForest | 86.19% | 72.04% | 72.36% | 72.17% | 0.7522 | 94.34% | 7.45% | 104.3556 | 15.9149 | 511199.6484 |
| DecisionTree | 85.95% | 71.88% | 72.25% | 71.98% | 0.7487 | 85.76% | 6.73% | 17.9391 | 0.4452 | 5472.1943 |
| LogisticRegression | 74.67% | 64.48% | 72.03% | 65.52% | 0.6221 | 92.66% | 18.94% | 86.6794 | 0.6643 | 5.1572 |
| GaussianNB | 63.28% | 59.93% | 70.83% | 58.29% | 0.5523 | 91.62% | 8.67% | 6.7303 | 3.0682 | 7.6621 |

### Cross-validation - category task

| Model | Accuracy (mean ± std) | Macro-F1 (mean ± std) |
|---|---|---|
| LightGBM | 87.92 ± 0.41 | 75.23 ± 0.84 |
| MLP | 81.53 ± 0.64 | 74.15 ± 0.55 |
| KNN | 83.90 ± 0.47 | 74.10 ± 0.62 |
| DecisionTree | 85.78 ± 0.30 | 72.90 ± 0.70 |
| RandomForest | 85.98 ± 0.24 | 72.56 ± 0.60 |
| LogisticRegression | 73.54 ± 0.59 | 63.97 ± 0.68 |
| GaussianNB | 63.58 ± 0.66 | 57.51 ± 0.93 |

## Hold-out test results - subcategory task

| Model | Accuracy | Precision_macro | Recall_macro | F1_macro | MCC | ROC_AUC | False_Alarm_Rate | Train_time_s | Inference_ms_per_1k | Model_size_KB |
|---|---|---|---|---|---|---|---|---|---|---|
| MLP | 66.36% | 58.00% | 59.84% | 55.75% | 0.6148 | 94.55% | 9.67% | 593.7404 | 19.4929 | 216.2266 |
| KNN | 66.10% | 55.36% | 57.11% | 54.68% | 0.6049 | 87.02% | 12.10% | 10.3582 | 519.0883 | 13479.8574 |
| LightGBM | 66.59% | 52.52% | 52.49% | 52.39% | 0.5983 | 94.37% | 6.90% | 167.3546 | 280.9249 | 18061.6250 |
| DecisionTree | 62.63% | 48.91% | 47.35% | 47.93% | 0.5541 | 71.26% | 7.21% | 25.6933 | 0.5578 | 13380.7939 |
| LogisticRegression | 61.13% | 48.32% | 49.59% | 47.53% | 0.5403 | 89.33% | 22.67% | 87.1740 | 1.4305 | 7.3135 |
| RandomForest | 62.35% | 46.92% | 46.33% | 46.59% | 0.5459 | 88.07% | 7.62% | 118.2519 | 26.6541 | 1146075.5000 |
| GaussianNB | 53.92% | 48.55% | 46.13% | 37.57% | 0.4985 | 88.90% | 22.48% | 10.4860 | 4.8845 | 11.9434 |

### Cross-validation - subcategory task

| Model | Accuracy (mean ± std) | Macro-F1 (mean ± std) |
|---|---|---|
| MLP | 66.06 ± 0.53 | 55.14 ± 0.46 |
| KNN | 66.42 ± 0.32 | 54.86 ± 0.35 |
| LightGBM | 68.52 ± 0.26 | 54.58 ± 0.51 |
| DecisionTree | 66.46 ± 0.31 | 52.55 ± 0.54 |
| RandomForest | 66.14 ± 0.25 | 51.75 ± 0.41 |
| LogisticRegression | 60.23 ± 0.23 | 46.81 ± 0.45 |
| GaussianNB | 52.51 ± 0.93 | 36.17 ± 1.45 |

### McNemar test (best vs. second-best model, hold-out)

- binary: LightGBM vs DecisionTree: chi2=66.781, p=3.034e-16 (n01=308, n10=135)
- category: LightGBM vs MLP: chi2=1743.752, p=0 (n01=5223, n10=1738)
- subcategory: MLP vs KNN: chi2=2.556, p=0.1099 (n01=4536, n10=4384)

## Leakage ablation (why 100 % appeared)

| Task | Protocol | Model | Rows_used | Accuracy | F1_macro | MCC |
|---|---|---|---|---|---|---|
| binary | A: original-style (all leaks) | LightGBM | 149909 | 100.00% | 100.00% | 1.0000 |
| binary | A: original-style (all leaks) | RandomForest | 149909 | 99.97% | 99.97% | 0.9994 |
| binary | B: corrected | LightGBM | 72051 | 98.49% | 95.96% | 0.9193 |
| binary | B: corrected | RandomForest | 72051 | 98.24% | 95.32% | 0.9064 |
| binary | B + identifiers kept | LightGBM | 136543 | 100.00% | 100.00% | 1.0000 |
| binary | B + identifiers kept | RandomForest | 136543 | 99.95% | 99.80% | 0.9960 |
| binary | B + duplicates kept | LightGBM | 149909 | 98.50% | 93.92% | 0.8789 |
| binary | B + duplicates kept | RandomForest | 149909 | 98.37% | 93.44% | 0.8693 |
| binary | B + SMOTE before split | LightGBM | 72051 | 98.79% | 98.63% | 0.9727 |
| binary | B + SMOTE before split | RandomForest | 72051 | 98.02% | 97.76% | 0.9554 |
| category | A: original-style (all leaks) | LightGBM | 149909 | 99.99% | 99.99% | 0.9999 |
| category | A: original-style (all leaks) | RandomForest | 149909 | 99.92% | 99.92% | 0.9989 |
| category | B: corrected | LightGBM | 72051 | 87.87% | 75.18% | 0.7795 |
| category | B: corrected | RandomForest | 72051 | 85.69% | 71.15% | 0.7399 |
| category | B + identifiers kept | LightGBM | 136543 | 99.99% | 99.98% | 0.9998 |
| category | B + identifiers kept | RandomForest | 136543 | 99.76% | 99.67% | 0.9956 |
| category | B + duplicates kept | LightGBM | 149909 | 86.34% | 80.37% | 0.7642 |
| category | B + duplicates kept | RandomForest | 149909 | 85.53% | 79.02% | 0.7485 |
| category | B + SMOTE before split | LightGBM | 72051 | 90.42% | 89.94% | 0.8771 |
| category | B + SMOTE before split | RandomForest | 72051 | 87.68% | 87.11% | 0.8417 |

## Feature selection (binary)

| Model | k_features | Accuracy | F1_macro | MCC | Train_time_s | Inference_ms_per_1k | Model_size_KB |
|---|---|---|---|---|---|---|---|
| LightGBM | 3 | 98.36% | 96.49% | 0.9299 | 4.1172 | 20.1526 | 2035.4619 |
| LightGBM | 5 | 98.60% | 96.96% | 0.9399 | 7.9421 | 16.2276 | 2039.6641 |
| LightGBM | 10 | 98.74% | 97.28% | 0.9460 | 10.5198 | 21.1951 | 2044.8691 |
| LightGBM | 15 | 98.72% | 97.24% | 0.9452 | 8.8901 | 32.0040 | 2049.1758 |
| LightGBM | 20 | 98.75% | 97.30% | 0.9463 | 11.5850 | 21.3407 | 2047.7432 |
| LightGBM | 30 | 98.75% | 97.32% | 0.9466 | 14.7756 | 16.9544 | 2047.2559 |
| LightGBM | 67 | 98.74% | 97.29% | 0.9462 | 22.7679 | 23.0862 | 2050.9248 |
| DecisionTree | 3 | 98.38% | 96.52% | 0.9306 | 0.5649 | 0.1609 | 510.1797 |
| DecisionTree | 5 | 98.42% | 96.61% | 0.9324 | 0.8091 | 0.1843 | 557.5625 |
| DecisionTree | 10 | 98.48% | 96.74% | 0.9350 | 2.2164 | 0.2094 | 544.8477 |
| DecisionTree | 15 | 98.47% | 96.72% | 0.9345 | 2.8578 | 0.2412 | 534.4766 |
| DecisionTree | 20 | 98.45% | 96.68% | 0.9338 | 5.9453 | 0.2871 | 533.3242 |
| DecisionTree | 30 | 98.44% | 96.69% | 0.9338 | 4.9349 | 0.3761 | 556.9570 |
| DecisionTree | 67 | 98.47% | 96.74% | 0.9349 | 8.3652 | 0.7555 | 553.0068 |

## Stream learning (prequential)

| Task | Stream | Strategy | Prequential_Accuracy | Prequential_F1_macro | Worst_chunk_accuracy | Retrains | Total_train_time_s |
|---|---|---|---|---|---|---|---|
| binary | time | Static | 11.88% | 10.61% | 0.00% | 0 | 0.8072 |
| binary | time | Periodic | 90.19% | 47.42% | 0.00% | 8 | 31.6979 |
| binary | time | Drift-triggered (DDM) | 97.42% | 49.35% | 27.40% | 37 | 58.6337 |
| binary | time | Online SGD | 98.13% | 49.53% | 21.60% | 0 | 0.3776 |
| binary | scenario | Static | 98.55% | 96.88% | 97.40% | 0 | 4.6972 |
| binary | scenario | Periodic | 98.63% | 97.06% | 97.60% | 8 | 36.4531 |
| binary | scenario | Drift-triggered (DDM) | 98.55% | 96.88% | 97.40% | 0 | 1.8323 |
| binary | scenario | Online SGD | 95.40% | 90.14% | 91.50% | 0 | 0.3492 |
| category | time | Static | 11.71% | 19.75% | 0.00% | 0 | 3.3507 |
| category | time | Periodic | 67.29% | 42.00% | 0.00% | 8 | 114.2656 |
| category | time | Drift-triggered (DDM) | 82.22% | 58.53% | 7.60% | 56 | 460.9247 |
| category | time | Online SGD | 97.91% | 77.77% | 18.60% | 0 | 1.0808 |
| category | scenario | Static | 20.54% | 30.01% | 13.50% | 0 | 6.6849 |
| category | scenario | Periodic | 83.74% | 73.60% | 17.50% | 8 | 121.2026 |
| category | scenario | Drift-triggered (DDM) | 73.66% | 69.16% | 52.50% | 3 | 21.7565 |
| category | scenario | Online SGD | 83.57% | 66.47% | 68.30% | 0 | 1.3455 |
