# Clinical Trial Data Curation

This repo contains scripts for:
- collecting raw ClinicalTrials.gov XML data
- filtering interventional drug trials with valid outcomes
- merging labels from TrialBench trial-approval-forecasting
- extracting serious adverse events (SAE) statistics
- basic visualization of SAE vs approval labels

## Structure

- `collect_raw_data.py` / `collect_disease_from_raw.py` / `filter_trials_with_valid_results.py` / `merge_trialbench_into_valid_trials.py`: trial curation pipeline.
- `extract_sae_from_valid_trials.py`: extract SAE info into `sae_data.json`.
- `visualization/`: plotting scripts (SAE vs labels, etc.).
- `utils.py`: shared helpers.

> Raw XML and commercial data (e.g. IQVIA) are **not** included in this repo.  
> Users must obtain data from official sources and respect their licenses.

