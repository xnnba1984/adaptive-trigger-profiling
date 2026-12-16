#!/usr/bin/env bash
# Reproduce all results of the article from the public data. Run from the repository root.
# B sets the number of bootstrap replicates (the article used 400). Each bootstrap script accepts a replicate range.
# The ranges below can be split across processes. A rerun skips the replicates already written.
# Replicate b = -1 is the original sample. With B below 400 the script checks the installation and skips the steps
# marked full, which need all 400 replicates.
set -euo pipefail
B=${B:-400}
PY=${PYTHON:-python3}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
full() { if [ "$B" -eq 400 ]; then "$@"; else echo "skipped with B = $B: $*"; fi; }

$PY data/download_data.py

# primary analysis and miss cost
for ds in fgv enzler iads; do $PY code/main_bootstrap.py run $ds results/main -1 $B; done
$PY code/main_bootstrap.py merge results/main
for ds in fgv enzler iads; do $PY code/miss_cost.py run $ds results/miss_cost -1 $B; done
$PY code/miss_cost.py merge results/miss_cost

# all strategies on the original sample
for ds in fgv enzler iads; do $PY code/strategies.py run $ds results/strategies; done

# robustness, threshold grid, Enzler noise-free contrast, daily impact, convergent validity
for mode in repcv sens logit; do $PY code/robustness.py $mode results/robustness/$mode; done
$PY code/threshold_grid.py results/threshold_grid
$PY code/frontier.py enzler_nf results/enzler_noise_free
$PY code/daily_impact_nested.py results/daily_impact
$PY code/validity.py results/validity

# recalibration, run time, factor model
for ds in fgv enzler iads; do $PY code/recalibration.py run $ds results/recalibration -1 $B; done
$PY code/recalibration.py merge results/recalibration
$PY code/runtime.py run results/runtime
for k in 1 3 5; do for ds in fgv enzler iads; do $PY code/factor_model.py run $ds $k results/factor_model -1 $B; done; done
$PY code/factor_model.py merge results/factor_model

# further sensitivity analyses
mkdir -p results/sensitivity
$PY code/basic_intervals.py results/sensitivity
$PY code/enzler_drift.py results/sensitivity
$PY code/enzler_strict.py results/sensitivity -1 $B
full $PY code/enzler_strict.py summarize results/sensitivity
$PY code/per_person_exposure.py results/sensitivity/per_person_exposure.json
$PY code/trumbull_overlap.py results/sensitivity/trumbull_overlap.json
for ds in fgv enzler iads; do $PY code/cases_only.py run $ds results/cases_only -1 $B; done
full $PY code/cases_only.py summarize results/cases_only
$PY code/enzler_drift_correction.py run results/enzler_drift_correction -1 $B
full $PY code/enzler_drift_correction.py summarize results/enzler_drift_correction
$PY code/trumbull_sensitivity.py run results/trumbull_sensitivity
$PY code/trumbull_sensitivity.py summarize results/trumbull_sensitivity
for ds in fgv enzler iads; do $PY code/equal_exposure.py run $ds results/equal_exposure -1 $B; done
full $PY code/equal_exposure.py summarize results/equal_exposure

# numbers and figures
full $PY code/make_numbers.py
full $PY code/export_tables.py
full $PY code/make_figures.py
