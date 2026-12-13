# Information at a random time

Code and stored results of the paper *Information at a random time* by Akshay Balsubramani. The notebooks write every
computed figure, results table and computed number of the paper from the stored results. The scripts in `reproduce/`
compute the stored results that the paper reports.

**Paper:** [paper/information-at-a-random-time.pdf](paper/information-at-a-random-time.pdf), rebuilt from the manuscript
at each release. The paper is not yet on arXiv.

An earlier version of the survival-factorization results was accepted at the NeurIPS 2026 workshop *E-values: from
Statistics to ML*.

## The paper

Evidence is often read at a time that was chosen after the data were seen, such as the most significant look of a
sequential test. Such a time is a random time and need not be a stopping time. The paper works in discrete time and
measures by two objects how such a time changes the evidence. The anticipation index of a time is the sum over `t` of
`P(tau = t | data up to t)`. The survival pair factors the conditional survival `S_t = P(tau > t | data up to t)` as
`S_t = (1 - F_t) M_t`, with a nondecreasing hazard clock `F` and a nonnegative martingale factor `M` of mean one.

The index and the factor are identically one together, and exactly at the pseudo-stopping times, the times at which
every bounded martingale keeps its mean. An honest time, one known once it has passed, is pseudo-stopping only if it is
a stopping time. The anticipation debt `E[log M_tau]` is the best expected log-growth of a bet on the path cashed at the
time. It is below one nat in discrete time.

At a finite horizon on a finite path space, the mutual information of the time and the path is the sum of the debt, a
clock alignment and a post-time revision. The anticipation distance is the relative entropy to the nearest law of the
time given the path that makes the time pseudo-stopping. It lies between the debt and the debt plus the revision.

A search debt prices the choice of an analysis in the same unit. A dashboard splits the apparent log-evidence of a report
into certified or audited log-evidence, the search debt and the log-factor at the reported time. The paper reads the two
debts on data:

- On semi-synthetic click streams built from the Upworthy Research Archive, the estimated anticipation debt of a report
  at the most significant look is 0.79 nats, under a grouping of the trajectories that is not sufficient for that
  report. It is zero for a stopping time that the grouping resolves.
- On 16,769 trials of ClinicalTrials.gov, the median trial whose posted primary outcomes differ from the ones first registered
  has 1.72 nats more search debt than the median trial whose outcomes agree.
- On the trials of the COMPare project, the median search debt is 0.98 nats for the trials that required a correction
  letter and 0.18 nats for the others.
- On 376 machine-learning leaderboards, the search debt of a submission grows with its date, at a pooled rate of 0.43
  nats per year.

## Where the paper's figures, table and numbers come from

| In the paper | Notebook in `notebooks/` | Stored results in `results/` | Script in `reproduce/` |
|---|---|---|---|
| The figure `eval_e_process_ledger.pdf` | `figures_eval.py` | `e_inflation_ledger_summary.json` | `e_inflation_ledger.py` |
| The figure `taxonomy_typology.pdf` | `figures_main.py` | none: a schematic, with debts from an exact enumeration | |
| The figure `argmax_horizon_scaling.pdf` | `figures_ledger.py` | `horizon_scaling.json` | `horizon_scaling.py` |
| The figure `reporting_rules.pdf` | `figures_ledger.py` | `reporting_rule_ledger.json` | `reporting_rules.py` |
| The figure `eval_model_search.pdf` | `figures_eval.py` | `model_search_debt.json`, `data_snooping_scaling_summary.json` | `model_search_debt.py`, `data_snooping_logK_scaling.py` |
| The figure `hot_hand_exact.pdf` | `figures_main.py` | none: an exact recursion | |
| The figure `real-corpus-deployment.pdf` | `1_figures_dashboard.py` | `full_scale_search_debt_ledger.json`, `leaderboard_depth_debt_inflation.json`, `leaderboard_per_benchmark_slopes.json` | `compare_full.py`, `pwc_full.py` |
| The figure `peeking-dichotomy.pdf` | `1_figures_dashboard.py` | `peeking_dichotomy_type_i.json` | `peeking_typeI.py` |
| The figure `overlap_staircase.pdf` | `figures_main.py` | `overlap_staircase_summary.json` | `overlap_staircase.py` |
| The figure `instance_ledger.pdf` | `figures_ledger.py` | `worked_instance_ledger.json` | `worked_instance_ledger.py` |
| The figure `structured-search-debt.pdf` | `1_figures_dashboard.py` | `structured_search_debt_tree.json` | `structured_search_debt.py` |
| The figure `best-arm-budget.pdf` | `1_figures_dashboard.py` | `best_arm_budget.json` | `best_arm_budget.py` |
| The table `upworthy_timing_reports.tex`, and the timing panel on click streams | `numbers_timing_panel.py` | `upworthy_timing_panel_summary.json`, `upworthy_anticipation_index_summary.json` | `upworthy_timing_panel.py`, `upworthy_anticipation_index.py` |
| The search debt on registered trials | `5_branch_libraries.py` | `full_scale_search_debt_ledger.json`, `current_record_concordance.json` | `compare_full.py`, `current_record_concordance.py` |
| The search debt on the COMPare trials | `4_corpus_scale_validation.py` | `compare_trials_search_debt.json` | `compare_mini.py` |
| The search debt on leaderboards | `6_leaderboards_and_peeking.py` | `leaderboard_depth_debt_inflation.json`, `leaderboard_per_benchmark_slopes.json` | `pwc_full.py` |
| The debt and the score gap of the model search on five tasks | `numbers_main.py`, `numbers_supplement.py` | `model_search_debt.json`, `data_snooping_scaling_summary.json`, `data_snooping_scaling_per_cell.jsonl` | `model_search_debt.py`, `data_snooping_logK_scaling.py` |
| The five enumerated times, and the report at the maximum of a wealth process | `numbers_ledger.py` | `worked_instance_ledger.json`, `reporting_rule_ledger.json` | `worked_instance_ledger.py`, `reporting_rules.py` |
| The best-of-`K` selection among i.i.d. continuous scores, the factor of the hot-hand selection, the two-step time, the example of dependent looks | `numbers_main.py` | none: closed forms and exact enumerations | |
| The debt of the hot-hand selection | `numbers_supplement.py` | none: an exact recursion | |

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The pinned versions need Python 3.11 or later. The pins of the notebooks' packages are the versions with which the notebooks
were recorded, and
`notebooks/OUTPUTS.json` has the Python version, the package versions and the SHA-256 of every input and output of each
run. Its `image` field names the recording environment, and its `images` block lists every package installed there.
In that environment a rerun writes the same bytes as the files in `figures/` and `tables/`.

## Quick start

```bash
python smoke_test.py                  # about a second; exits non-zero on any failure
python notebooks/figures_ledger.py    # each notebook also runs as a plain script
```

`smoke_test.py` compares the code with values that the mathematics fixes. On an enumerated walk it checks the
factorization, the representation formula, the separation of the times by the factor `M` and the separation of a
stopping time from a pseudo-stopping time by the clock `F`. On the three-step instance of the paper (three fair signs
and an independent uniform draw from four values) it reads the stored `results/worked_instance_ledger.json` and checks that the three ledger terms of the argmax time sum to its
mutual information `(3/2) log 2`, that its distance is `log 2`, and that `debt < distance < debt + revision < mutual
information`.

## Notebooks

Each notebook is a Python file in the percent format of jupytext, with its executed `.ipynb` beside it. The notebooks
read the stored results in `results/` (see `results/README.md`) and run no experiment. Each takes about a minute or less
on a CPU. Figures go to `figures/` as PDF, and those of `figures_main.py` and `figures_eval.py` also as PNG. Tables go
to `tables/` as LaTeX `tabular` fragments, and numbers go to `results/numbers_*.json` at full precision.

The five numbered notebooks and `numbers_timing_panel.py` are on the search debt, the dashboard and the data:

| Notebook | Writes |
|---|---|
| `1_figures_dashboard.py` | `real-corpus-deployment`: the search debt on the trial registry and on the leaderboards. Also `peeking-dichotomy` (the type-I error of a fixed-`n` test that is repeated at every look and of an e-process, against Ville's bound), `best-arm-budget` (the samples needed to certify the best of `K` arms) and `structured-search-debt` (the debt of a declared hypothesis tree, path by path). |
| `2_body_numbers.py` | Summary numbers of a declared hypothesis tree, best-arm selection, the type-I error of repeated looks and the two corpora of the figure `real-corpus-deployment`. |
| `4_corpus_scale_validation.py` | The search debt on the COMPare trials. |
| `5_branch_libraries.py` | The search debt on the trial registry: the suppression and undeclared-search debts and their matcher sensitivity. |
| `6_leaderboards_and_peeking.py` | The growth of the search debt on the leaderboards, and the type-I error of repeated looks. |
| `numbers_timing_panel.py` | The timing panel on the click streams built from the Upworthy Research Archive, and the paper's table `upworthy_timing_reports`. |

The others are on the survival pair, the anticipation debt and the ledger:

| Notebook | Writes |
|---|---|
| `figures_ledger.py` | `instance_ledger`: the ledger and the distance of five times on the three-step instance. Also `reporting_rules` (the ledger, the distance and the reported wealth of five reporting rules) and `argmax_horizon_scaling` (the ledger of the argmax time against the horizon). |
| `numbers_ledger.py` | The numbers of the ledger studies, and the exact anticipation index of each of the five times. |
| `numbers_main.py` | Closed forms, exact enumerations and the readings of the model search. |
| `numbers_supplement.py` | The numbers of four studies: the debt of the hot-hand selection, the expectation guarantee at six times, the price of choosing the reported time and the model search. |
| `figures_main.py` | `taxonomy_typology` (the types of random times), `hot_hand_exact` (the exact hit rate after a streak) and `overlap_staircase` (the price of a choice among stopping times). |
| `figures_eval.py` | Two figures: `eval_model_search` (the anticipation debt of a model search and its score gap) and `eval_e_process_ledger` (the expectation guarantee of 19 e-processes and of the factor at six times of an enumerated walk). |
| `eval_reproduction.py` | Writes no file. It checks the stored debts of the model search: it derives them again from the stored scores, and their i.i.d. values from the closed form. |
| `webpage_animations.py` | Two animations, `martingale_factor_evolution.gif` and `information_at_the_time.gif`. |

`figure_common.py` and `figure_style.py` in the same folder are modules of these notebooks.

The first animation draws the factor `M_t` on all 256 paths of the fair walk at horizon 8. It stays at one for the first
passage to 1, a stopping time, and fans out for the argmax time, whose debt is 0.62 nats. The second draws, for each of
the five times of the three-step instance, the information about the time that is reached by its arrival and the
information that is added after the time.

In the `numbers_*.json` files, the keys `at` and `_at` give words that stand just before a number in a text, and
`_in` names a section, figure or table of a text by its label. They serve a comparison of a text with the file.

## Scripts

`survival_factorization.py` enumerates a finite filtration, weights every path by its exact probability and computes the
survival pair of any random time on it. The scripts in `reproduce/` run from this folder, most of them without
arguments. The docstring of a script says what it computes, how to run it and which files it writes. Most scripts take
less than three minutes on a CPU. The longest are `best_arm_budget.py` (about 15 minutes),
`data_snooping_logK_scaling.py` (about 11 on four cores, most of it training models), `upworthy_anticipation_index.py`
(about 7) and `upworthy_timing_panel.py` (about 4).

These compute the results that the paper reports:

| Script | Computes |
|---|---|
| `upworthy_timing_panel.py`, `upworthy_anticipation_index.py` | The anticipation debt and the anticipation index of reporting rules on click streams built from the Upworthy Research Archive, with their permutation floors. |
| `compare_full.py` | The search debt on trials of ClinicalTrials.gov: the first registered outcomes against the posted ones, from the stored records of the registry. |
| `current_record_concordance.py` | On one page of 1,000 trials, how often the current registered primary outcomes agree with the posted ones, with a positive control. |
| `compare_mini.py` | The search debt on the COMPare trials. |
| `pwc_full.py` | The search debt along the archived Papers-with-Code leaderboards, with one row per leaderboard. |
| `worked_instance_ledger.py`, `worked_instance_field.py` | The ledger and the distance of five times on the three-step instance. The second file defines the instance in exact rationals. |
| `reporting_rules.py` | The ledger of five reporting rules on a betting protocol of eight fair signs, with the wealth `E_t = prod_{s<=t} (1 + xi_s/2)`. |
| `horizon_scaling.py` | The ledger of the argmax time of a fair walk at horizons 2 to 12, with the anticipation distance through horizon 9. |
| `data_snooping_logK_scaling.py` | A best-of-`K` model search on five tabular tasks of OpenML and three synthetic score pools, for `K` from 2 to 256: the score gap of the winner against `sqrt(log K)` and the score pools read by `model_search_debt.py`. Its first run downloads the five tasks (`data/README.md`). |
| `model_search_debt.py` | The anticipation debt `E[log M]` at the selected index of the same search, exact for its sampling design with the ties among the scores, on the five stored pools and on a pool of 512 scores without ties, for `K` from 2 to 256. It also checks the debt and `E[M_t] = 1` by Monte Carlo on the search's own sub-pools, and gives the i.i.d. values of the paper's proposition. It reads `results/data_snooping_scaling_summary.json`, trains nothing and runs in about a minute. |
| `e_inflation_ledger.py` | The mean `E[E_tau]` of 19 e-processes at six random times, exact on enumerated walks at horizon 7 and by Monte Carlo on a Gaussian walk, with the diagnostics of the factor `M` at each time. |
| `overlap_staircase.py` | The price of choosing the reported time among `k` stopping times, nested and disjoint, against the bound `log k + log(1 - O_k/k)`, where `O_k = E[sum_j W_j - max_j W_j]` is the paper's peeking excess `V_k`: exact on an enumerated walk at `T = 9`, and by Monte Carlo on 100,000 Gaussian walks at `T = 256` for `k` up to 64. |
| `peeking_typeI.py` | The type-I error of repeated looks with a fixed-`n` test and with a mixture e-process. |
| `structured_search_debt.py` | The search debt of a declared hypothesis tree with 2,448 leaves. |
| `best_arm_budget.py` | The samples needed to certify the best of `K` arms, with one fixed rival as a control, and the rate of false certification under a null. |

These are modules of the notebooks and the scripts:

| Script | Computes |
|---|---|
| `hot_hand_rate.py` | A module of three notebooks: the exact expected hit rate after a streak of a fair coin, by a forward recursion. |
| `survival_factorization_taxonomy.py` | The step law and the stop hazard of the enumerated walk, read by `numbers_supplement.py`. Run as a script, it checks the factorization `S_t = (1 - F_t) M_t` of six times on the walk to rounding error. One of the tests runs that check. The option `--horizon` sets the size of the enumeration. |
| `p_hacking_dashboard_eval.py` | The search debt and the corpus metrics used by `compare_full.py`, `compare_mini.py` and `pwc_full.py`. The script `current_record_concordance.py` also imports the module. |

The scripts write to `reproduce/`, beside the script or under `reproduce/output/`, and leave the stored copies in
`results/` as they are. Two scripts write elsewhere: `best_arm_budget.py` and `structured_search_debt.py` redraw their
figure in `figures/` unless given `--outdir`.

## Data

No figure, table or reported number needs a download. Four scripts read public files, which `python data/fetch_data.py`
downloads; `data/README.md` lists them. `data_snooping_logK_scaling.py` downloads its five OpenML tasks itself.
`current_record_concordance.py` reads the live registry of clinical trials, so a new run can differ from the stored
reading, which is of 3 December 2026.

`compare_full.py` reads stored records of ClinicalTrials.gov, the registry of the U.S. National Library of Medicine, as
of 11 July 2026. They are in `results/registry_outcomes_2026-07-11.jsonl.gz`: the registration number of each trial, the
titles of its outcomes, the class of its sponsor, the masking, the phase and the year of registration. No other part of
a record is kept. The registry has newer versions of them, and its
[terms and conditions](https://clinicaltrials.gov/about-site/terms-conditions) apply.

## Tests

```bash
python -m pip install pytest
python -m pytest tests/ -q
```

The tests run the smoke test, `notebooks/eval_reproduction.py` and one script of `reproduce/`.

## Layout

```
survival_factorization.py    the enumeration of a finite filtration and the survival pair on it
smoke_test.py                a check against values that the mathematics fixes
notebooks/                   the notebooks, their executed copies and OUTPUTS.json, the record of their runs
reproduce/                   the scripts
results/                     the stored results and the recorded numbers
figures/                     the figures and the two animations
tables/                      the tables, as LaTeX fragments
data/                        a script that downloads the public inputs, and a list of them
tests/                       the tests
paper/                       the paper's PDF
```

## Cite

Please cite the paper. Its entry is in `CITATION.cff` in this folder.
