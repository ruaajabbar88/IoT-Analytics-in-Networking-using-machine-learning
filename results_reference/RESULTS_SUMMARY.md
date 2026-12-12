# Results summary (generated automatically by run_all.py)

Gradient boosting used: **HistGB (LightGBM-style)**, SMOTE: built-in (src/models.py).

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
| HistGB (LightGBM-style) | 98.72% | 98.09% | 96.43% | 97.24% | 0.9451 | 99.67% | 6.71% | 11.6169 | 9.4175 | 2134.3906 |
| DecisionTree | 98.46% | 97.04% | 96.43% | 96.73% | 0.9346 | 96.47% | 6.38% | 3.5322 | 0.2675 | 561.1318 |
| RandomForest | 98.40% | 97.09% | 96.07% | 96.57% | 0.9315 | 98.86% | 7.14% | 13.7860 | 3.8662 | 57207.5176 |
| MLP | 98.18% | 96.95% | 95.23% | 96.07% | 0.9216 | 99.26% | 8.83% | 146.6602 | 14.7409 | 209.6650 |
| KNN | 97.29% | 93.68% | 95.05% | 94.35% | 0.8872 | 98.13% | 8.03% | 1.7223 | 106.2351 | 13478.9941 |
| LogisticRegression | 91.70% | 81.29% | 88.73% | 84.34% | 0.6962 | 95.67% | 15.36% | 4.3826 | 0.3274 | 2.6992 |
| GaussianNB | 64.30% | 63.71% | 79.00% | 58.59% | 0.3988 | 79.03% | 0.75% | 1.7840 | 0.4333 | 3.3555 |

### Cross-validation - binary task

| Model | Accuracy (mean ± std) | Macro-F1 (mean ± std) |
|---|---|---|
| HistGB (LightGBM-style) | 98.43 ± 0.11 | 96.63 ± 0.24 |
| RandomForest | 98.27 ± 0.11 | 96.33 ± 0.23 |
| DecisionTree | 97.97 ± 0.09 | 95.73 ± 0.19 |
| MLP | 97.97 ± 0.29 | 95.63 ± 0.59 |
| KNN | 97.25 ± 0.14 | 94.26 ± 0.28 |
| LogisticRegression | 90.46 ± 0.23 | 83.00 ± 0.42 |
| GaussianNB | 63.84 ± 0.26 | 58.23 ± 0.20 |

## Hold-out test results - category task

| Model | Accuracy | Precision_macro | Recall_macro | F1_macro | MCC | ROC_AUC | False_Alarm_Rate | Train_time_s | Inference_ms_per_1k | Model_size_KB |
|---|---|---|---|---|---|---|---|---|---|---|
| HistGB (LightGBM-style) | 88.75% | 76.86% | 77.52% | 77.07% | 0.7984 | 97.58% | 7.01% | 63.9511 | 39.2249 | 10146.9443 |
| MLP | 82.94% | 73.82% | 83.01% | 75.58% | 0.7417 | 96.89% | 8.77% | 336.0550 | 12.6778 | 212.9961 |
| KNN | 83.47% | 72.87% | 80.10% | 74.56% | 0.7378 | 93.80% | 10.26% | 3.2780 | 106.4899 | 13478.7480 |
| DecisionTree | 86.01% | 72.07% | 72.55% | 72.22% | 0.7500 | 85.91% | 6.88% | 7.5637 | 0.2967 | 5512.6162 |
| RandomForest | 86.17% | 71.98% | 72.40% | 72.16% | 0.7522 | 95.21% | 7.50% | 26.6068 | 8.0842 | 512180.1504 |
| LogisticRegression | 74.65% | 64.42% | 71.99% | 65.54% | 0.6212 | 92.64% | 19.47% | 16.5323 | 0.1758 | 3.7852 |
| GaussianNB | 63.35% | 59.99% | 70.88% | 58.40% | 0.5528 | - | 8.70% | 3.4000 | 0.8834 | 4.9727 |

### Cross-validation - category task

| Model | Accuracy (mean ± std) | Macro-F1 (mean ± std) |
|---|---|---|
| HistGB (LightGBM-style) | 87.68 ± 0.30 | 75.03 ± 0.66 |
| KNN | 83.87 ± 0.58 | 74.18 ± 0.67 |
| MLP | 81.14 ± 0.50 | 73.76 ± 0.26 |
| DecisionTree | 86.01 ± 0.32 | 73.28 ± 0.68 |
| RandomForest | 86.06 ± 0.27 | 72.71 ± 0.45 |
| LogisticRegression | 73.37 ± 0.61 | 63.89 ± 0.48 |
| GaussianNB | 63.65 ± 0.71 | 57.77 ± 1.13 |

## Hold-out test results - subcategory task

| Model | Accuracy | Precision_macro | Recall_macro | F1_macro | MCC | ROC_AUC | False_Alarm_Rate | Train_time_s | Inference_ms_per_1k | Model_size_KB |
|---|---|---|---|---|---|---|---|---|---|---|
| MLP | 66.37% | 57.39% | 59.74% | 55.61% | 0.6135 | 94.51% | 10.18% | 235.3479 | 14.8577 | 215.7441 |
| KNN | 66.14% | 55.29% | 57.07% | 54.68% | 0.6050 | 87.03% | 12.35% | 1.6191 | 102.3877 | 13479.8574 |
| HistGB (LightGBM-style) | 65.99% | 52.57% | 53.94% | 52.87% | 0.5935 | 81.81% | 13.85% | 97.6200 | 65.4505 | 17832.6758 |
| DecisionTree | 62.68% | 49.03% | 47.41% | 48.03% | 0.5547 | 71.27% | 7.27% | 6.9838 | 0.3483 | 13545.2158 |
| LogisticRegression | 61.18% | 47.90% | 49.01% | 47.04% | 0.5400 | 89.28% | 23.66% | 15.0370 | 0.2118 | 4.8789 |
| RandomForest | 62.34% | 46.88% | 46.29% | 46.55% | 0.5459 | 89.01% | 7.56% | 25.1217 | 13.4348 | 1148477.8301 |
| GaussianNB | 54.02% | 49.59% | 46.11% | 37.71% | 0.4998 | - | 22.18% | 1.6149 | 1.4230 | 7.1289 |

### Cross-validation - subcategory task

| Model | Accuracy (mean ± std) | Macro-F1 (mean ± std) |
|---|---|---|
| KNN | 66.51 ± 0.21 | 55.03 ± 0.33 |
| MLP | 65.85 ± 0.60 | 54.41 ± 0.88 |
| HistGB (LightGBM-style) | 68.00 ± 0.15 | 54.05 ± 0.17 |
| DecisionTree | 66.66 ± 0.33 | 52.91 ± 0.48 |
| RandomForest | 66.28 ± 0.26 | 51.94 ± 0.24 |
| LogisticRegression | 60.31 ± 0.23 | 46.99 ± 0.41 |
| GaussianNB | 52.51 ± 1.01 | 36.17 ± 1.52 |

### McNemar test (best vs. second-best model, hold-out)

- binary: HistGB (LightGBM-style) vs DecisionTree: chi2=47.309, p=6.064e-12 (n01=306, n10=157)
- category: HistGB (LightGBM-style) vs MLP: chi2=1642.227, p=0 (n01=5251, n10=1838)
- subcategory: MLP vs KNN: chi2=2.096, p=0.1477 (n01=4613, n10=4474)

## Leakage ablation (why 100 % appeared)

| Task | Protocol | Model | Rows_used | Accuracy | F1_macro | MCC |
|---|---|---|---|---|---|---|
| binary | A: original-style (all leaks) | HistGB (LightGBM-style) | 149909 | 100.00% | 100.00% | 1.0000 |
| binary | A: original-style (all leaks) | RandomForest | 149909 | 99.98% | 99.98% | 0.9995 |
| binary | B: corrected | HistGB (LightGBM-style) | 72051 | 98.47% | 95.92% | 0.9185 |
| binary | B: corrected | RandomForest | 72051 | 98.25% | 95.34% | 0.9068 |
| binary | B + identifiers kept | HistGB (LightGBM-style) | 136543 | 100.00% | 99.99% | 0.9998 |
| binary | B + identifiers kept | RandomForest | 136543 | 99.96% | 99.83% | 0.9966 |
| binary | B + duplicates kept | HistGB (LightGBM-style) | 149909 | 98.47% | 93.82% | 0.8767 |
| binary | B + duplicates kept | RandomForest | 149909 | 98.39% | 93.47% | 0.8698 |
| binary | B + SMOTE before split | HistGB (LightGBM-style) | 72051 | 98.66% | 98.49% | 0.9698 |
| binary | B + SMOTE before split | RandomForest | 72051 | 98.02% | 97.75% | 0.9553 |
| category | A: original-style (all leaks) | HistGB (LightGBM-style) | 149909 | 99.99% | 99.99% | 0.9999 |
| category | A: original-style (all leaks) | RandomForest | 149909 | 99.91% | 99.92% | 0.9989 |
| category | B: corrected | HistGB (LightGBM-style) | 72051 | 87.56% | 75.16% | 0.7758 |
| category | B: corrected | RandomForest | 72051 | 85.69% | 71.13% | 0.7399 |
| category | B + identifiers kept | HistGB (LightGBM-style) | 136543 | 99.99% | 99.97% | 0.9997 |
| category | B + identifiers kept | RandomForest | 136543 | 99.80% | 99.73% | 0.9964 |
| category | B + duplicates kept | HistGB (LightGBM-style) | 149909 | 85.89% | 80.07% | 0.7592 |
| category | B + duplicates kept | RandomForest | 149909 | 85.56% | 79.12% | 0.7498 |
| category | B + SMOTE before split | HistGB (LightGBM-style) | 72051 | 89.82% | 89.32% | 0.8694 |
| category | B + SMOTE before split | RandomForest | 72051 | 87.42% | 86.83% | 0.8383 |

## Feature selection (binary)

| Model | k_features | Accuracy | F1_macro | MCC | Train_time_s | Inference_ms_per_1k | Model_size_KB |
|---|---|---|---|---|---|---|---|
| HistGB (LightGBM-style) | 3 | 98.47% | 96.70% | 0.9344 | 2.0367 | 4.9022 | 2098.3838 |
| HistGB (LightGBM-style) | 5 | 98.50% | 96.74% | 0.9353 | 2.2152 | 4.9050 | 2101.6533 |
| HistGB (LightGBM-style) | 10 | 98.67% | 97.12% | 0.9429 | 3.7834 | 5.2122 | 2106.0557 |
| HistGB (LightGBM-style) | 15 | 98.68% | 97.15% | 0.9434 | 4.6975 | 6.2150 | 2112.6982 |
| HistGB (LightGBM-style) | 20 | 98.73% | 97.26% | 0.9456 | 5.3080 | 5.9325 | 2116.1582 |
| HistGB (LightGBM-style) | 30 | 98.74% | 97.28% | 0.9459 | 6.4251 | 7.1257 | 2122.9951 |
| HistGB (LightGBM-style) | 67 | 98.76% | 97.32% | 0.9468 | 12.3665 | 6.6313 | 2134.3906 |
| DecisionTree | 3 | 98.37% | 96.50% | 0.9303 | 0.3328 | 0.1174 | 510.4922 |
| DecisionTree | 5 | 98.40% | 96.56% | 0.9314 | 0.5370 | 0.1049 | 569.1250 |
| DecisionTree | 10 | 98.47% | 96.72% | 0.9345 | 1.5024 | 0.1408 | 548.5977 |
| DecisionTree | 15 | 98.41% | 96.59% | 0.9319 | 1.8356 | 0.1545 | 544.6328 |
| DecisionTree | 20 | 98.45% | 96.69% | 0.9338 | 1.8907 | 0.2428 | 535.3555 |
| DecisionTree | 30 | 98.41% | 96.61% | 0.9321 | 2.5534 | 0.2937 | 568.8320 |
| DecisionTree | 67 | 98.48% | 96.77% | 0.9354 | 3.9271 | 0.5186 | 560.9756 |

## Stream learning (prequential)

| Task | Stream | Strategy | Prequential_Accuracy | Prequential_F1_macro | Worst_chunk_accuracy | Retrains | Total_train_time_s |
|---|---|---|---|---|---|---|---|
| binary | time | Static | 11.71% | 10.48% | 0.00% | 0 | 0.4997 |
| binary | time | Periodic | 90.33% | 47.46% | 0.00% | 8 | 18.0592 |
| binary | time | Drift-triggered (DDM) | 97.21% | 49.29% | 27.40% | 44 | 45.4221 |
| binary | time | Online SGD | 98.13% | 49.53% | 21.60% | 0 | 0.1700 |
| binary | scenario | Static | 98.55% | 96.87% | 97.20% | 0 | 1.3311 |
| binary | scenario | Periodic | 98.70% | 97.19% | 97.60% | 8 | 17.6787 |
| binary | scenario | Drift-triggered (DDM) | 98.55% | 96.87% | 97.20% | 0 | 1.2418 |
| binary | scenario | Online SGD | 95.42% | 90.16% | 91.40% | 0 | 0.1580 |
| category | time | Static | 11.71% | 19.89% | 0.00% | 0 | 0.5142 |
| category | time | Periodic | 67.61% | 42.05% | 0.00% | 8 | 72.4787 |
| category | time | Drift-triggered (DDM) | 82.82% | 60.04% | 9.10% | 50 | 235.4598 |
| category | time | Online SGD | 97.91% | 77.77% | 18.60% | 0 | 0.5021 |
| category | scenario | Static | 20.51% | 29.89% | 13.60% | 0 | 3.0424 |
| category | scenario | Periodic | 83.54% | 73.27% | 17.40% | 8 | 68.8026 |
| category | scenario | Drift-triggered (DDM) | 80.49% | 72.93% | 18.00% | 2 | 10.7133 |
| category | scenario | Online SGD | 83.55% | 66.46% | 68.20% | 0 | 0.5118 |
