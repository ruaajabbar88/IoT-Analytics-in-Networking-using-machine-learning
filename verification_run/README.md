# Verification run

A complete second run of `run_all.py` (section 6 of the notebook) and `run_extra.py` (section 10) on Google Colab,
started from an empty cache with the current code, to check that the stored results can be reproduced.

* Data file MD5: `bd544510d4909a8da60a348faa4a50e9` (the same file as the reference run); code fingerprint: `283e848451`
  (see `environment_results_lightgbm.json` and `run_info_results_extra.json`).
* `comparison_results_lightgbm.csv`: all 195 values of `results_lightgbm/` reproduced exactly (difference 0.0000).
* `comparison_results_extra.csv`: all metric values of `results_extra/` reproduced exactly.
* Only run times (training and inference times) differ between runs, as expected for timing measurements.
