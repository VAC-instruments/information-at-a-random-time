# Stored results

This folder has the outputs of the runs and the files of numbers that the notebooks write (`numbers_*.json`). Every file
without that prefix is the output of a run, or a table that a run or a notebook reads.

- `*_summary.json` is the aggregate of a run.
- `*_per_cell.jsonl` has the rows behind it, one JSON object per line. Two of these files are read by no notebook.
- The other `.json` files are outputs of runs without a file of rows here.
- `registry_outcomes_2026-07-11.jsonl.gz` has the records of ClinicalTrials.gov that `compare_full.py` reads.

A `.json` file reads with `json.load`, and a `.jsonl` file with one `json.loads` per line (after `gzip.open` if it
ends in `.gz`). A rerun of a script gives the stored numbers up to rounding error and solver tolerance, and up to the
times that it measures.

The scripts in the tables are in `../reproduce/`, and the notebooks in `../notebooks/`. A name that starts with an
underscore stands for the first name of its row with `_summary.json` replaced.

## Results that the paper reports

| File | Content | Script | Read by |
|---|---|---|---|
| `full_scale_search_debt_ledger.json` | The search debt on 16,769 trials of ClinicalTrials.gov, from the first registered and the posted outcomes: its distribution, its split by the primary-switch flag, and its sensitivity to the matching threshold. The registry was read on 11 July 2026. The paper reports the blocks `provenance`, `debt_summary`, `H1_debt_and_switch_flag`, `H1_direction_check`, `matcher_threshold_sensitivity` and `matcher_independent_count_signal`. | `compare_full.py` | `1_figures_dashboard`, `2_body_numbers`, `5_branch_libraries` |
| `registry_outcomes_2026-07-11.jsonl.gz` | The records behind it, one JSON line per trial with a posted primary outcome, 17,988 in all and in the order in which the registry returned them: the registration number, the primary and secondary outcomes as first registered and as posted with the results, the class of the sponsor, the masking, the phase and the year of registration. 318 lines have no registered outcomes because the first registered version was not retrieved, and 901 have that version but no registered primary outcome, which leaves the 16,769 trials of the search debt. | `compare_full.py` with `--acquire` read the registry | `compare_full.py` |
| `current_record_concordance.json` | One results page of 1,000 trials: how often the current registered primary outcomes differ from the posted ones, with a positive control and the registry's data timestamp. | `current_record_concordance.py` | `5_branch_libraries` |
| `compare_trials_search_debt.json` | The search debt on the COMPare trials: the suppression debt, the undeclared-search debt, and their sum split by COMPare's decision on a correction letter. The paper reports the blocks `provenance`, `debt_summary` and `H1_debt_and_letter_decision`. | `compare_mini.py` | `4_corpus_scale_validation` |
| `leaderboard_depth_debt_inflation.json` | The growth of the search debt with the submission date on the archived Papers-with-Code leaderboards: the pooled slope and the spread of the slopes over the boards. The paper reports the blocks `provenance`, `achieved_scale`, `corpus_qc`, `H4_pooled_random_effects_dersimonian_laird`, `H4_cross_benchmark_consistency`, `exhibit_top15_climbing_benchmarks` and `exhibit_bottom8_benchmarks`. | `pwc_full.py` | `1_figures_dashboard`, `2_body_numbers`, `6_leaderboards_and_peeking` |
| `leaderboard_per_benchmark_slopes.json` | One row per admitted leaderboard: its counts and its slope. | `pwc_full.py` | `1_figures_dashboard`, `6_leaderboards_and_peeking` |
| `upworthy_timing_panel_summary.json` | The timing panel on semi-synthetic click streams built from the Upworthy Research Archive: for each reporting rule and click model, the estimated anticipation debt, its permutation floor and the excess. The paper reports the run's settings and counts, in the block `provenance`. | `upworthy_timing_panel.py` | `numbers_timing_panel` |
| `upworthy_anticipation_index_summary.json` | The same reports under the paper's grouping: the estimated debt and the anticipation index, with the mean and the spread of the index over the trajectories and their permutation floors. The paper reports the cells of the grouping `flag_thr` for three reports: `discovery`, `lastmax` and `lookahead`. | `upworthy_anticipation_index.py` | `numbers_timing_panel` |
| `worked_instance_ledger.json` | Five random times on the three-step instance of 32 atoms: the ledger terms, the mutual information, the floor of the debt, the anticipation distance and further quantities of the instance. Probabilities are exact rationals up to the final logarithm. Each distance is the value of a convex program at solver precision. The paper reports the block `times`. | `worked_instance_ledger.py` | `figures_ledger`, `numbers_ledger`, `webpage_animations` |
| `reporting_rule_ledger.json` | Five reporting rules on eight fair signs under a wealth process: the ledger terms, the mutual information, the floor of the debt, the mean reported wealth, the expected log-wealth at the report and the anticipation distance. | `reporting_rules.py` | `figures_ledger`, `numbers_ledger` |
| `peeking_dichotomy_type_i.json` | The type-I error of a fixed-`n` test repeated at every look and of a mixture e-process, by the number of looks, at two levels. | `peeking_typeI.py` | `1_figures_dashboard`, `2_body_numbers`, `6_leaderboards_and_peeking` |
| `best_arm_budget.json` | The samples needed to certify the best of `K` arms, at five arm counts and four rates, with a fixed-rival control and the rate of false certification under a null. | `best_arm_budget.py` | `1_figures_dashboard`, `2_body_numbers` |
| `structured_search_debt_tree.json` | The search debt of a declared hypothesis tree with 2,448 leaves: the flat debt, the range of the structured debt, and its mean under two walks. | `structured_search_debt.py` | `1_figures_dashboard`, `2_body_numbers` |
| `horizon_scaling.json` | The argmax time of a fair walk at horizons 2 to 12: the ledger terms and the floor of the debt, and the anticipation distance through horizon 9. | `horizon_scaling.py` | `figures_ledger`, `numbers_ledger` |
| `e_inflation_ledger_summary.json`, `_per_cell.jsonl` | The mean `E[E_tau]` of 19 e-processes and of the factor, exact at six times on an enumerated walk at horizon 7. The paper reports the block `arm_a_enumerated_exact`. | `e_inflation_ledger.py` | `figures_eval` (the summary), `numbers_supplement` (the summary) |
| `overlap_staircase_summary.json`, `_per_cell.jsonl` | The price of a choice among `k` stopping times, nested and disjoint, on an enumerated arm and a Gaussian arm. | `overlap_staircase.py` | `figures_main` (the summary), `numbers_supplement` (the summary) |
| `data_snooping_scaling_summary.json`, `_per_cell.jsonl` | A model search on five tabular tasks and three synthetic score pools, for `K` from 2 to 256, with 500 replicates per cell: the 512 scores of each task's pool, a single-ratio statistic of the selection, and the score gap of the winner. The paper reports the score gap, in the block `results.summary`, and the debt that `model_search_debt.py` computes from the pools in the block `datasets`. | `data_snooping_logK_scaling.py` | `eval_reproduction` (the summary), `figures_eval` (the summary), `numbers_supplement` |
| `model_search_debt.json` | The anticipation debt of the same search at the selected index, exact for its sampling design with the ties among the scores, on the five pools above and on a pool of 512 scores without ties, for `K` from 2 to 256, with a Monte Carlo check on the search's sub-pools and the i.i.d. values. | `model_search_debt.py` | `eval_reproduction`, `figures_eval`, `numbers_main`, `numbers_supplement` |

## Numbers

Each file is written by the notebook of the same name, and no notebook reads it, except that `webpage_animations` reads
one debt of `numbers_main.json`.

| File | Content |
|---|---|
| `numbers_timing_panel.json` | The timing panel on the click streams built from the Upworthy Research Archive. |
| `numbers_1_figures_dashboard.json`, `numbers_2_body_numbers.json`, `numbers_4_corpus_scale_validation.json`, `numbers_5_branch_libraries.json`, `numbers_6_leaderboards_and_peeking.json` | The search debt, the dashboard, and the trial and leaderboard data. |
| `numbers_ledger.json` | The ledger of the three-step instance, of the reporting rules and of the argmax time. |
| `numbers_main.json`, `numbers_supplement.json` | Closed forms, exact enumerations, the e-inflation ledger, the price of choosing a time and the model search. |

In these files the keys `at` and `_at` give words that stand just before a number in a text, and `_in` names a
section, figure or table of a text by its label. They serve a comparison of a text with the file. The values are at full
precision; a text prints them rounded.

## Notes

- **Click streams.** The archive gives the impressions and the clicks of each package. The streams of clicks over the
  looks are constructed from them, so the readings of the timing panel are semi-synthetic.
- **Rounding errors.** The residuals of exact identities are rounding errors. A computation that sums in another order
  has residuals of the same size and not the same digits, and the checks compare the size.
