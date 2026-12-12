# Data

No figure, table or reported number needs a download. The notebooks read the stored results in `results/`, and the exact
enumerations and the simulations generate their own inputs.

Some scripts in `reproduce/` compute stored results from public sources. `python data/fetch_data.py`, run from the
folder above this one, downloads the files below. It compares each with the sha256 of the copy that the stored results
were computed from, and leaves a file that is already there in place.

| File | Source | Read by |
| --- | --- | --- |
| `data/registered_vs_published_outcomes.csv` | The public table of the COMPare project (Goldacre et al., Trials 2019;20:118): the numbers of registered and of published outcomes of 67 trials. The stored result used the table as it was on 11 July 2026. | `reproduce/compare_mini.py` |
| `data/upworthy-archive-exploratory-packages-03.12.2020.csv` | The exploratory file of the Upworthy Research Archive, <https://osf.io/jd64p/> (CC BY 4.0). | `reproduce/upworthy_timing_panel.py` and `reproduce/upworthy_anticipation_index.py`, which also download it on their first run |
| `reproduce/.pwc_cache/` | The evaluation tables of the Papers-with-Code archive, the dataset `pwc-archive/evaluation-tables` on Hugging Face (CC BY-SA), and the accuracy table of <https://github.com/modestyachts/imagenet-testbed>. | `reproduce/pwc_full.py`, which also downloads them on its first run |

`reproduce/data_snooping_logK_scaling.py` downloads five classification tasks of OpenML, <https://www.openml.org>, on its first run: adult, covertype, higgs, electricity and MiniBooNE, each in version 1, about 52 MB with scikit-learn's `fetch_openml`. They go to `data/openml/`; `data/fetch_data.py` does not fetch them.

The records of ClinicalTrials.gov that `reproduce/compare_full.py` reads are in `results/`. With `--acquire` the script
reads the registry anew; its history endpoint refused automated requests on 8 December 2026, and the script then stops with
a message. `reproduce/current_record_concordance.py` reads one page of the live registry.
