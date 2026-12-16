# Adaptive misophonia trigger profiling: analysis code and extended results

This repository contains the code for the article

> Shi E, Wang L, Francis AL, Xi NM. Adaptive testing maps individual misophonia triggers with fewer high-distress sounds: a retrospective evaluation in three public data sets.

Archived on Zenodo: https://doi.org/10.5281/zenodo.24909355 (all versions). Version 1.1.0 is
https://doi.org/10.5281/zenodo.25309779 and version 1.0.0 is https://doi.org/10.5281/zenodo.24909356.

The adaptive test chooses each next sound to reduce the expected number of misclassified sounds, with a penalty on
sounds that are likely to cause high distress. The code replays each participant's ratings through the test, with
population models fitted only on other participants. It compares the adaptive test with fixed short forms, with
self-reported triggers and with playing all sounds.

Version 1.1.0 adds the extended methods and results of the article (`docs/`), every result table as a CSV file
(`results/tables/`) and a script that applies the test to a new sound set (`code/new_sound_set.py`).

## Data

The four data sets are public and are not redistributed here. `data/download_data.py` downloads each file from its
original repository into `data/raw/` and compares it with the SHA-256 checksum in `data/MANIFEST.csv`.

| Key | Data set | Source | License |
|---|---|---|---|
| `fgv` | Andermane N, Nowak M, Ward J, Bauer M. Profiling misophonia in adults [data set]. OSF; 2022. | https://doi.org/10.17605/osf.io/27fgv | CC BY 4.0 |
| `enzler` | Enzler F, Loriot C, Fournier P, Noreña AJ. A psychoacoustic test for misophonia assessment. Sci Rep. 2021;11:11044. Supplementary Information 1 to 3. | https://doi.org/10.1038/s41598-021-90355-8 | CC BY 4.0 |
| `iads` | Trumbull J. Using a standardized sound set to help characterize misophonia: the International Affective Digitized Sounds [data set]. Dryad; 2024. | https://doi.org/10.5061/dryad.gtht76hv4 | CC0 1.0 |
| `w9ukb` | Bauer M, Williams D, Bendall R. Psychometric and sound-response profiles in decreased sound tolerance conditions [data set]. OSF; 2026. | https://doi.org/10.17605/osf.io/w9ukb | CC BY-NC-ND 4.0 |

The keys `fgv`, `enzler` and `iads` are the data set arguments of the analysis scripts. The `w9ukb` data enter only
the validity analysis. The download script takes the Trumbull file from the Zenodo copy of the Dryad record
(record 10927571).

## Requirements

The analyses used Python 3.12.7 with NumPy 1.26.4, SciPy 1.13.1, pandas 2.2.2, scikit-learn 1.5.1, statsmodels
0.14.2, openpyxl 3.1.5 and Matplotlib 3.9.2. `requirements.txt` pins these versions. The figures use the Arial font
when it is installed.

## Running the analyses

Run all commands from the repository root. `run_all.sh` downloads the data and runs every analysis in order:

```
bash run_all.sh
```

Each script writes to its own folder under `results/`. The bootstrap scripts take a range of replicates. Replicate
b = -1 is the original sample. The article used 400 replicates, the default of `run_all.sh`. A short run such as
`B=2 bash run_all.sh` checks the installation. It skips the steps that need all 400 replicates, which are the
summaries of four sensitivity analyses and the numbers and figures of the article. The replicate ranges can be split
across processes. A rerun skips the replicates already written. The Trumbull analyses take the longest because each
participant rated a different set of sounds.

| Script | Analysis | Output |
|---|---|---|
| `main_bootstrap.py` | Primary comparison of the adaptive test with the accuracy-optimized fixed short form, with the retraining bootstrap | `results/main/` |
| `miss_cost.py` | Classification thresholds for different costs of a missed trigger | `results/miss_cost/` |
| `strategies.py` | All strategies on the original sample (Table 2) | `results/strategies/` |
| `robustness.py` | Repeated cross-validation, threshold settings and logit-scale model | `results/robustness/` |
| `threshold_grid.py` | Threshold and penalty grid on the folds of the primary analysis | `results/threshold_grid/` |
| `frontier.py` | Enzler noise-free contrast | `results/enzler_noise_free/` |
| `daily_impact_nested.py` | Daily-impact validity | `results/daily_impact/` |
| `validity.py` | Convergent validity in the w9ukb data | `results/validity/` |
| `recalibration.py` | Cross-fitted recalibration of trigger probabilities | `results/recalibration/` |
| `runtime.py` | Run time of the selection step and the posterior update | `results/runtime/` |
| `factor_model.py` | Factor-model population covariance | `results/factor_model/` |
| `basic_intervals.py` | Basic bootstrap intervals for the primary comparison | `results/sensitivity/` |
| `enzler_drift.py` | Order drift across the three Enzler ratings | `results/sensitivity/` |
| `enzler_strict.py` | Enzler participants who meet the original misophonia definition | `results/sensitivity/` |
| `per_person_exposure.py` | Person-level high-distress plays | `results/sensitivity/` |
| `trumbull_overlap.py` | Pairwise-covariance diagnostics for the Trumbull data | `results/sensitivity/` |
| `cases_only.py` | Models trained on the misophonia group only | `results/cases_only/` |
| `enzler_drift_correction.py` | Enzler comparison with drift-corrected first ratings | `results/enzler_drift_correction/` |
| `trumbull_sensitivity.py` | Trumbull shrinkage and score settings | `results/trumbull_sensitivity/` |
| `equal_exposure.py` | Comparison at equal exposure with the retraining bootstrap | `results/equal_exposure/` |
| `make_numbers.py` | Every number reported in the article, with its source file | `results/numbers/` |
| `make_figures.py` | Figures 1 to 6 | `results/figures/` |
| `export_tables.py` | Every result table as a CSV file | `results/tables/` |
| `new_sound_set.py` | Fit, evaluate and run the adaptive test on a new sound set | chosen by the user |

`engine.py` holds the population model, the posterior updates and the selection rules. `andermane.py`,
`andermane_checklist.py`, `enzler.py`, `trumbull.py` and `daily_impact.py` load the data. `trumbull_designs.py`
builds the fixed short forms for the Trumbull data, and `factor_cov.py` fits the factor model.

## Results

`results/numbers/NUMBERS.json` lists every number reported in the article with its unrounded value and its source
file. `results/numbers/NUMBERS.md` shows the same list as a table. `results/figures/` holds the figures of the
article. `results/tables/` holds every table of the article (Tables 1 to 3), its Supplementary Information (Tables
S1 to S8) and the extended methods and results (Tables E1 to E21) as CSV files. `results/tables/INDEX.csv` lists
where each table appears. These files come from the full runs. The scripts write all other result files when they
run.

## Extended methods and results

`docs/extended_methods_and_results.docx` and `docs/extended_methods_and_results.pdf` give the full methods and all
result tables (Tables E1 to E21). They include the results that the article cites as extended results: every test
length, all strategies with 12 sounds, every exposure penalty and miss cost, the expanded comparison of bootstrap
intervals, all settings of the threshold grid, each factor model and the computation times.

## Applying the test to a new sound set

`code/new_sound_set.py` needs only a rating matrix: a CSV file with one row per previous listener and one column per
sound, in which higher ratings mean a more aversive sound. Empty cells are allowed. The trigger threshold (`--tau`)
and the high-distress threshold (`--tau-hi`) are set on the rating scale.

```
python code/new_sound_set.py fit ratings.csv --out model.npz
python code/new_sound_set.py evaluate ratings.csv --tau 50 --tau-hi 75 --K 8 --lam 1 \
    --group-col group --eval-group misophonia --out-prefix results/new_set/eval
python code/new_sound_set.py next model.npz --tau 50 --tau-hi 75 --lam 1 --rated "chewing=82" "rain=10"
```

`fit` estimates the population model, the mean and covariance of the ratings, and saves it. `evaluate` replays each
listener's ratings through the adaptive test and the accuracy-optimized fixed form under person-level
cross-validation, as in the article, and reports misclassifications, high-distress plays, missed triggers, false
alarms and sensitivity for both designs. Its intervals come from a person-level bootstrap with the fitted models
held fixed. When listeners rated different subsets of the sounds, each listener is replayed on the sounds that
listener rated, as for the Trumbull data. `next` is for a live session. It proposes the next sound from the ratings
given so far and lists the posterior trigger probability and the predicted chance of high distress for every sound.
`--lam` sets the exposure penalty and `--w` the miss cost. A sound is classified as a trigger when its posterior
probability reaches 1/(1 + w). Ratings are treated as measured without error. `enzler.py` and `main_bootstrap.py`
show the model for repeated, noisy ratings.

With the Trumbull rating matrix of the article, `evaluate` reproduces the eight-sound results of the original
sample for the adaptive test and the accuracy-optimized fixed form. With all 418 participants of the Andermane
rating table, instead of the 416 whose ratings could be linked to the screening questionnaire, the results differ
slightly from those of the article.

## License

The code is released under the MIT License (`LICENSE`). The files in `results/` are released under the Creative
Commons Attribution 4.0 International License (`LICENSE-results.md`).

## Citation

Please cite the article and this archive. `CITATION.cff` gives both.
