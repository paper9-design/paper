# How Far Does Entropy Go? Duplicates, Confounding, Drift and Padding in Entropy-Based Detection of Malicious PE Files

Code and results accompanying the manuscript of the same title (under double-anonymous review).

The analysis measures how much the entropy of the first PE section, alone or with the raw size and virtual
size of the same section header, separates malicious from benign Windows executables, on two datasets:
*PE Section Headers* and EMBER 2018. It studies duplicated first sections (leakage under random
cross-validation), confounding by section size, temporal drift, and robustness to appending bytes, using
exact bounds on the entropy of a padded section.

## Data (not included)

- **PE Section Headers**: A. Oliveira, *Malware Analysis Datasets: PE Section Headers*, IEEE Dataport, 2019,
  doi:[10.21227/2czh-es14](https://doi.org/10.21227/2czh-es14). Place `pe_section_headers.csv` in the repository root.
- **EMBER 2018**: H. S. Anderson and P. Roth, *EMBER: An Open Dataset for Training Static PE Malware Machine
  Learning Models*, arXiv:1804.04637. Download and extract the EMBER 2018 feature files (`*features*.jsonl`), then run
  `python extended/extract_ember_sections.py <ember_folder> ember_first_sections.csv` (standard library only) to
  produce the first-section CSV used below.

## Reproduce

```bash
pip install -r requirements.txt
# Self-test of the exact padding check on synthetic data (no dataset needed, about 1 minute)
python extended/test_exact_certificate.py
# PE Section Headers: main analysis (about 12 minutes on 2 cores)
jupyter nbconvert --to notebook --execute --inplace entropy_malware_analysis.ipynb
# Extended experiments on PE Section Headers (about 7 minutes)
python extended/extended_experiments.py pe_section_headers.csv
# EMBER 2018 (about 13 minutes)
python extended/ember_experiments.py ember_first_sections.csv
# EMBER classifiers, ablation, ROC scores and near-duplicate grouping on distinct sections (about 25 minutes)
python extended/ember_classifiers.py ember_first_sections.csv
python extended/ember_classifiers_groups.py ember_first_sections.csv
# Further padding attacks: benign-looking padding, growing variant within the alignment slack,
# fixed variant below a raw/virtual size anomaly rule (about 15 minutes)
python extended/padding_variants.py pe_section_headers.csv ember_first_sections.csv
# Confidence intervals
python extended/confidence_intervals.py pe_section_headers.csv ember_first_sections.csv   # C1
python extended/ci_oliveira.py pe_section_headers.csv                                      # C2, C4
python extended/ci_ember_temporal.py pe_section_headers.csv ember_first_sections.csv      # C3
```

All random seeds are fixed (`SEED = 42`). Multi-threaded training can introduce floating-point differences of
the order of 1e-6 between runs; reported values are unaffected at the precision shown.

## Contents

| Path | Content |
|---|---|
| `entropy_malware_analysis.ipynb` | Cleaning, duplicate audit, section-level dataset, rules, classifiers (DT, RF, XGBoost), Wilcoxon and DeLong tests, ablation, leakage check, size-matched design, padding analysis, figures |
| `results/` | Tables and figures produced by the notebook |
| `extended/extended_experiments.py` | Information content and monotone (append-robust) model, padding attacks with the virtual size growing or fixed, adversarial training, near-duplicate grouping, virtual address feature → `results_ext/` |
| `extended/extract_ember_sections.py` | Extracts first-section features from the EMBER raw feature files |
| `extended/ember_experiments.py` | EMBER: descriptives and duplicate audit, leakage, temporal split, family-grouped CV, size-matched design, padding attacks, first-section name groups → `results_ember/` |
| `extended/ember_classifiers.py`, `ember_classifiers_groups.py` | EMBER distinct sections: DT, RF, XGBoost with E, S, E+S, ablation, DeLong tests, out-of-fold scores for the ROC figure, near-duplicate grouping → `results_ember/r9_*` |
| `extended/padding_variants.py` | Padding with benign-looking entropy, growing variant within the alignment slack, fixed variant with raw size at most 4 KiB above virtual size (exact check) → `results_ext/x5_padding_variants.csv` |
| `extended/confidence_intervals.py`, `ci_oliveira.py`, `ci_ember_temporal.py` | Bootstrap and Wilson 95% intervals → `results_ci/` |
| `extended/exact_certificate.py` | Exact check of guaranteed evasion: evaluates the model on every constant piece of the entropy interval of Proposition 1 (used by the notebook, `extended_experiments.py`, `ember_experiments.py`, `ci_oliveira.py`) |
| `extended/test_exact_certificate.py` | Self-test of the exact check against a dense grid on synthetic data |
| `scripts/vt_relabel_check.py` | Re-check of doubtful benign labels on VirusTotal (needs your own API key) |

## Licence

MIT (see `LICENSE`). The datasets are distributed by their authors under their own terms.
