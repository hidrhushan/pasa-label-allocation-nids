# Label allocation for flow-based intrusion detection under drift

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25281543.svg)](https://doi.org/10.5281/zenodo.25281543)

Code and derived results for the paper

> B. S. Chaudhari, S. D. Kale, N. P. Mankar. *Where should the analyst's labels go? A chronological, budget-matched evaluation of label allocation for flow-based intrusion detection under drift.* Submitted to Computers & Security, 2026.

The study replays Kyoto 2006+, UNSW-NB15 and CSE-CIC-IDS2018 in timestamp order, charges every label-allocation strategy through one label ledger, and compares eleven strategies (including PASA, a prior-aware, shift-decomposed allocation rule, and our earlier LBDA method) at label budgets of 0.25%, 0.5% and 1% of the evaluated flows.

## Contents

| Path | What it is |
|---|---|
| `src/pasa/` | The experiment package: chronological loaders (`data.py`), all strategies (`methods.py`, `lbda_core.py`), the test-then-label protocol and metrics (`protocol.py`) and the runner (`run.py`). |
| `notebooks/` | The Google Colab notebooks used for every run: `PASA_experiments_colab_v3.ipynb` (main comparison and ablations at 0.5%) and the three `PASA_v3_budget_*.ipynb` notebooks (0.25% and 1%). |
| `analysis/` | `analyze_cm.py` (pooled macro-F1 and block tests from confusion matrices), `budget_analysis.py` (budget study). |
| `results/` | Summary tables (main comparison, ablations, attack-versus-normal metrics, budget study with block tests), the budget figure, and `confusion_matrices_b0.5.zip`: the per-window confusion matrices of all 156 runs at the 0.5% budget (every strategy and the five ablations, seeds 0-2, plus the full-label reference, on three datasets). Each `.npz` holds `window_cms` (49 windows x C x C), `method` and `seed`; `analysis/analyze_cm.py` recomputes every 0.5% number in the paper from them. |

## Datasets

No dataset is redistributed here. Download them from the official sources:

- **Kyoto 2006+** as packaged by AnoShift: https://github.com/bit-ml/AnoShift (the notebook downloads the archive automatically). Original data: http://www.takakura.com/Kyoto_data/
- **UNSW-NB15** (files `UNSW-NB15_1.csv` ... `UNSW-NB15_4.csv`): https://research.unsw.edu.au/projects/unsw-nb15-dataset
- **CSE-CIC-IDS2018** (Processed Traffic Data for ML Algorithms): https://www.unb.ca/cic/datasets/ids-2018.html, or `aws s3 cp --no-sign-request --recursive "s3://cse-cic-ids2018/Processed Traffic Data for ML Algorithms/" <dir>`

Please respect each dataset's terms of use and cite the original papers.

## Reproducing the results

```bash
pip install -r requirements.txt
cd src
# main comparison on one dataset, 0.5% budget, seeds 0-2
python -m pasa.run --dataset unsw --path /path/to/unsw --target 500000 --windows 50 \
    --budget-frac 0.005 --seeds 0 1 2 --methods all_main --oracle --tag _v3_b0.5 --out ../runs
python ../analysis/analyze_cm.py ../runs ../out
```

Every run writes `cm_<dataset><tag>__<method>__s<seed>.npz` (per-window confusion matrices), `per_window_<dataset><tag>.csv`, `ledger_<dataset><tag>.csv` (labels consumed) and `meta_<dataset><tag>.json`. Finished runs are skipped when a command is repeated, so an interrupted run can be resumed.

The runs in the paper used free Google Colab CPU runtimes; one dataset at one budget takes roughly 2-4 hours.

## Licence

Code: MIT (see `LICENSE`). Derived results (tables, confusion matrices, ledgers): CC BY 4.0.

## Archive

A citable archive of this repository (version 1.0) is on Zenodo: https://doi.org/10.5281/zenodo.25281543
