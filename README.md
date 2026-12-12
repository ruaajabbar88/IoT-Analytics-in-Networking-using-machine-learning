# IoT Analytics in Networking using Machine Learning

Code and results for the revised master's thesis *IoT Analytics in Networking using Machine Learning*: intrusion detection in IoT networks on the **IoTID20** dataset, with a leakage-free evaluation protocol.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ruaajabbar88/IoT-Analytics-in-Networking-using-machine-learning/blob/main/notebooks/IoTID20_Colab.ipynb)

## Main findings (thesis run, `results_lightgbm/`)

All numbers below, and all numbers in Chapter 4 of the thesis, come from one run of `run_all.py --backend lightgbm` on Google Colab (2 CPUs; scikit-learn, LightGBM and imbalanced-learn).

1. **The 100 % accuracy of the original pipeline came from data leakage.** Reproducing that pipeline (identifier columns kept, duplicates kept, SMOTE before the split) gives 100.00 % macro-F1 for LightGBM and 99.97 % for Random Forest. Keeping the identifier columns alone is enough to return to 100 %: Timestamp, Dst_Port and Flow_ID become the three most important features, and the six identifier columns together hold 53 % of the Random-Forest importance.
2. **68.6 % of IoTID20 rows are exact duplicates** once identifiers are removed (429,555 of 625,783). 195,860 unique flows and 67 features remain.
3. **No honest evaluation can reach 100 %.** Some identical flows carry different labels, which caps the reachable accuracy at 99.43 % (binary), 95.61 % (5 categories) and 79.55 % (9 sub-categories).
4. **Leakage-free results** (70/30 hold-out, best macro-F1): 97.32 % binary (LightGBM; accuracy 98.76 %, false-alarm rate 6.67 %), 77.69 % category (LightGBM), 55.75 % sub-category (MLP; not significantly better than KNN, McNemar p = 0.11).
5. **Edge deployment:** a Decision Tree on 3 features keeps 96.52 % macro-F1 (−0.77 points) and predicts about 140× faster than LightGBM on all 67 features (0.16 vs 23.09 ms per 1,000 flows on Colab).
6. **Concept drift:** when attack families appear one after another (category task), a static model falls to 20.5 % accuracy. Periodic retraining restores 83.7 % with 8 retrains; DDM-triggered retraining restores 73.7 % with 3 retrains and less than one fifth of the training time, and never retrains on the drift-free (shuffled) binary stream. The DDM result is sensitive to the base model (80.5 % with scikit-learn's histogram gradient boosting).

### Leakage ablation (macro-F1, test split)

| Protocol | Binary LightGBM | Binary RF | Category LightGBM | Category RF |
|---|---|---|---|---|
| A: original-style (all leaks) | 100.00 % | 99.97 % | 99.99 % | 99.92 % |
| B: corrected | 95.96 % | 95.32 % | 75.18 % | 71.15 % |
| B + identifiers kept | 100.00 % | 99.80 % | 99.98 % | 99.67 % |
| B + duplicates kept | 93.92 % | 93.44 % | 80.37 % | 79.02 % |
| B + SMOTE before split | 98.63 % | 97.76 % | 89.94 % | 87.11 % |

Run on a stratified 150,000-row sample of the raw file. All other tables are in [`results_lightgbm/RESULTS_SUMMARY.md`](results_lightgbm/RESULTS_SUMMARY.md).

### Two result folders

| Folder | Back-end | Role |
|---|---|---|
| `results_lightgbm/` | LightGBM + imbalanced-learn (Colab) | **numbers reported in the thesis** |
| `results_reference/` | scikit-learn `HistGradientBoostingClassifier` + built-in SMOTE | cross-check: 192 of 195 values agree with `results_lightgbm/` within one percentage point; the 3 exceptions are DDM stream results |

## Experiments

| # | Experiment | Code | Output folder |
|---|---|---|---|
| 1 | Batch learning: 7 models × 3 tasks, hold-out + 5-fold CV, McNemar test, cost metrics | `src/exp_batch.py` | `batch/` |
| 2 | Leakage ablation (explains the 100 %) | `src/exp_leakage.py` | `leakage/` |
| 3 | Feature selection for edge gateways | `src/exp_features.py` | `features/` |
| 4 | Stream learning under concept drift (prequential, DDM) | `src/exp_stream.py` | `stream/` |

Models: Gaussian NB, KNN, Random Forest, LightGBM (original study) + Decision Tree, Logistic Regression, MLP (added).

## Dataset

The CSV (`IoT Network Intrusion Dataset.csv`, about 300 MB) is **not included**: it exceeds GitHub's 100 MB file limit. Download it from the [IoTID20 page](https://sites.google.com/view/iot-network-intrusion-dataset) (Google Drive folder) or from a Kaggle copy. Both result folders used the file with MD5 `bd544510d4909a8da60a348faa4a50e9` (625,783 rows, 86 columns).

Cite: I. Ullah and Q. H. Mahmoud, "A Scheme for Generating a Dataset for Anomalous Activity Detection in IoT Networks," *Canadian AI 2020*, LNCS 12109, Springer, 2020. doi:[10.1007/978-3-030-47358-7_52](https://doi.org/10.1007/978-3-030-47358-7_52)

## How to run

### On Google Colab
Open `notebooks/IoTID20_Colab.ipynb` (badge above), check the dataset path in section 4, and run sections 1–8 in order. Section 6 reproduces the thesis results with LightGBM; section 9 (the scikit-learn cross-check) is optional. Results are saved to Google Drive (`MyDrive/IoTID20_thesis_results/`), so a disconnect loses nothing. Section 3 (mount Google Drive) must run before any experiment; the notebook stops with a clear message if it has not.

### Locally
```bash
pip install -r requirements.txt
# the thesis numbers (LightGBM)
python run_all.py --data "IoT Network Intrusion Dataset.csv" --backend lightgbm --out results
python tools/compare_results.py results_lightgbm results

# the scikit-learn cross-check
python run_all.py --data "IoT Network Intrusion Dataset.csv" --backend sklearn --out results_sk
python tools/compare_results.py results_reference results_sk

# quick smoke test (minutes; numbers not for the thesis)
python run_all.py --data "IoT Network Intrusion Dataset.csv" --quick --out results_quick
```

### Back-ends
| `--backend` | Gradient boosting | SMOTE | Stored results |
|---|---|---|---|
| `lightgbm` | `lightgbm.LGBMClassifier` | imbalanced-learn | `results_lightgbm/` (thesis) |
| `sklearn` | scikit-learn `HistGradientBoostingClassifier` (histogram GBDT modelled on LightGBM) | built-in (`src/models.py`) | `results_reference/` |

### Resuming
Every finished model, fold, protocol and stream run is saved in `<out>/_cache/`. If a run stops (for example a Colab disconnect), run the same command again and it continues. `--no-resume` starts from scratch.

### Testing without the dataset
```bash
python tools/make_synthetic.py --rows 40000 --out synthetic_TEST_ONLY.csv
python run_all.py --data synthetic_TEST_ONLY.csv --quick --out results_synthetic
```
Synthetic data only checks that the code runs. Never report its numbers.


The resume cache is keyed by the run settings, the MD5 of the data file and a fingerprint of the code (`run_all.py`, `run_extra.py` and `src/`), so a changed dataset or changed code never reuses old results; `run_extra.py` applies the same check (see `run_info.json`) and accepts `--force`.

A complete second run from an empty cache reproduced every stored metric exactly; see `verification_run/`.

### Additional experiments (review)
```bash
python run_extra.py --data "IoT Network Intrusion Dataset.csv" --backend lightgbm --out results_extra
```
E1 compares class-imbalance handling (no resampling, SMOTE, random oversampling, class weighting); E2 compares the random split with a split that keeps identical feature vectors together; E3 tests the sensitivity of DDM to its warning and drift thresholds. On Colab, run section 10 of the notebook. The results reported in the thesis (Tables 10, 11 and 15) are stored in `results_extra/`.

## Repository layout
```
run_all.py                 entry point (all experiments)
src/data.py                loading and cleaning (identifiers, inf/NaN, constant columns, duplicates)
src/models.py              models, SMOTE, leakage-free training, back-ends
src/metrics.py             metrics, McNemar test, figures
src/exp_*.py               the four experiments
src/report.py              builds RESULTS_SUMMARY.md
tools/compare_results.py   compares two runs number by number
tools/make_synthetic.py    synthetic IoTID20-like data for testing
notebooks/IoTID20_Colab.ipynb
results_lightgbm/          results reported in the thesis (LightGBM, Colab)
results_reference/         scikit-learn cross-check run
```

## Reproducibility notes
- Fixed seed (42); the split, SMOTE and every model are deterministic for a given library version. Repeating the scikit-learn run on the same machine gave identical values for all 195 compared values.
- Different library versions change most values by less than one percentage point; `tools/compare_results.py` reports every difference.
- Cross-validation uses a stratified 50,000-flow sample and the leakage ablation a stratified 150,000-row sample, to keep run time manageable; hold-out, feature-selection and stream experiments use all 195,860 flows.
- Timing columns (training and inference time) depend on the machine and vary between runs.

---

## دليل سريع بالعربية

**الرفع على GitHub:**
1. المستودع يجب أن يكون **Public** حتى يفتحه Colab بدون كلمة مرور.
2. اضغط **Add file → Upload files**، واسحب الملفات والمجلدات بالماوس إلى الصفحة (نافذة "choose your files" لا تقبل المجلدات)، ثم اضغط **Commit changes**.
3. لا ترفع ملف البيانات CSV، فحجمه أكبر من حد GitHub. ولا ترفع المجلد الفرعي `_cache` من مجلدات النتائج.

**التشغيل على Colab:**
1. ضع ملف `IoT Network Intrusion Dataset.csv` في Google Drive داخل **My Drive**.
2. افتح الدفتر من زر **Open in Colab** أعلى الصفحة.
3. شغّل الأقسام 1–4 بالترتيب دائماً قبل أي تجربة. القسم 3 يربط Google Drive، والقسم 4 يتحقق من ملف البيانات.
4. القسم 6 يعيد إنتاج نتائج الرسالة (LightGBM) ويقارنها بمجلد `results_lightgbm`، والقسمان 7 و8 يعرضان النتائج ويحمّلانها. القسم 9 اختياري: نسخة scikit-learn للمقارنة مع `results_reference` فقط، ولا تحتاجه الرسالة.
5. النتائج تُحفظ في Google Drive داخل `IoTID20_thesis_results`. إذا انقطع الاتصال، شغّل الأقسام 1–4 ثم نفس القسم، فيكمل من حيث توقف.
