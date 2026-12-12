# Security policy

## Report a vulnerability

Email akshay@vac.bio with "security" in the subject line. Please do not open a public
issue for a security problem.

Say which file and which commit are affected, what an attacker could do, and how to
reproduce the problem.

## Supported versions

Fixes go into the `main` branch. The paper folder pins the versions it was tested with.

## File and network access

The notebooks in `papers/information-at-a-random-time` read files inside that folder and write figures, tables
and numbers into the same folder. They make no network requests. Neither does
`smoke_test.py`. Installing the folder's requirements downloads packages from PyPI.

Seven scripts in `papers/information-at-a-random-time` make network requests:

| Script | Requests |
| --- | --- |
| `data/fetch_data.py` | Downloads the table of the COMPare project from a public Google sheet, one file of the Upworthy Research Archive from the Open Science Framework, the archived Papers-with-Code evaluation tables from the Hugging Face Hub, and one file of the ImageNet testbed from GitHub. It compares each file with a stored SHA-256. |
| `reproduce/pwc_full.py` | Downloads the evaluation tables and the ImageNet file when they are missing. |
| `reproduce/compare_full.py` | Reads the trial records stored in `results/`. With `--acquire` it reads ClinicalTrials.gov through its public API and the history-of-changes endpoint of its website. |
| `reproduce/current_record_concordance.py` | Reads trial records from the public interface of ClinicalTrials.gov. |
| `reproduce/data_snooping_logK_scaling.py` | Downloads five model-selection datasets from OpenML, about 52 MB, into `data/openml/` on its first run. |
| `reproduce/upworthy_timing_panel.py`, `reproduce/upworthy_anticipation_index.py` | Download one file of the Upworthy Research Archive from the Open Science Framework when it is missing, and check its SHA-256. |

The other scripts in `reproduce/` make no network requests. Those that read data read local files.
