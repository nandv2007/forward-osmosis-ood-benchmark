# Auditing Out-of-Domain Generalization and Uncertainty in Forward Osmosis

Reproducible code, curated chemical structure mappings, validation split definitions, evaluation tables, and LaTeX manuscript sources for:

> **Auditing Out-of-Domain Generalization and Uncertainty in Forward Osmosis**  
> Nandhini Venkatesan and Nirmalraj J  
> Department of Computer Science and Engineering, Amrita School of Computing, Amrita Vishwa Vidyapeetham, Chennai, India

---

## Overview

Machine learning surrogates for forward osmosis (FO) micropollutant rejection and water flux ($J_w$) are commonly evaluated using random train--test splits, which can overstate generalization to unseen solutes, membrane chemistries, or experimental setups. This repository provides an end-to-end, leak-free audit across **six validation regimes** on the open *ChemEngML/MP_FO_ML* compilation:

1. **`E1_Random`**: 5-fold shuffled cross-validation (in-distribution interpolation).
2. **`E2_ChemCluster`**: 5-fold group holdout by Taylor--Butina chemical clusters (distance cutoff `0.40`, Tanimoto similarity $\ge 0.60$, 87 clusters across 102 compounds), verified with 14-character InChIKey connectivity assertions.
3. **`E3_MemFamily`**: 4-fold leave-one-membrane-family-out split (`Cellulose_Triacetate_CTA`, `Aquaporin_Biomimetic_AQP`, `Polyamide_TFC_PA`, `NonPA_Polymeric`).
4. **`E4_StrictIntersection`**: Strict unseen-family $\times$ unseen-cluster intersection holdout (excluding both the test membrane family and test chemical cluster from training).
5. **`E5_LOSO_Study`**: Leave-one-study-out group holdout by `Reference ID`.
6. **`E6_SetupGroup`**: 5-fold group split across experimental setups **excluding `Operating Time (h)`** to prevent time-series trajectory leakage across folds.

---

## Repository Structure

```text
├── README.md
├── LICENSE
├── requirements.txt
├── notebooks/
│   └── fo_unified_reproducible_benchmark.ipynb   # Full end-to-end reproducible notebook
├── src/
│   └── run_benchmark.py                          # Standalone Python pipeline & audit checks
├── data/
│   └── pubchem_smiles_registry.json              # Canonical SMILES resolved for all 102 micropollutants
├── results/
│   └── tables/
│       ├── table1_membrane_audit.csv
│       ├── table4_pooled_and_perfold_metrics_E1_E6.csv
│       ├── per_fold_metrics_E1_E6.csv
│       ├── e2_cluster_granularity_sensitivity.csv
│       ├── table5_uncertainty_all_splits_E1_E6.csv
│       ├── table6_applicability_domain_all_splits_E1_E6.csv
│       ├── shap_grouped_steric_stability_E1_E6.csv
│       ├── shap_top_features_removal_rate.csv
│       └── oof_predictions_E1_E6.csv
└── paper/
    └── main.tex                                  # IEEE conference LaTeX manuscript
```

---

## Dataset Setup

The raw dataset is hosted publicly on Zenodo under CC-BY-4.0:
- **Dataset:** *ChemEngML/MP_FO_ML*
- **Zenodo DOI:** `10.5281/zenodo.15748192`
- **Reference Paper:** M. Jafari, C. Tzirtzipi, A. M. Aghdam, N. M. Chahartagh, and B. Castro Dominguez, *"AI-assisted prediction and optimization of micropollutants removal with forward osmosis membranes,"* *Journal of Membrane Science*, vol. 733, p. 124346, 2025.

Download `Dataset.csv` from the Zenodo record and place it at `data/Dataset.csv` (note: `notebooks/fo_unified_reproducible_benchmark.ipynb` will also automatically download `Dataset.csv` if it is not already present locally).

---

## Quickstart

### 1. Install Dependencies
```bash
python -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run the Full Notebook or Script
- **Via Jupyter / Kaggle / Colab:** Open and run `notebooks/fo_unified_reproducible_benchmark.ipynb` top-to-bottom.
- **Via Command Line:**
```bash
python src/run_benchmark.py
```

---

## Key Features & Reproducibility Guarantees

- **33-Feature Primary Set (`no-Stokes`):** Combines $\log_{10}$ initial micropollutant concentration, 5 reported solute descriptors, 16 RDKit 2D molecular descriptors, 5 membrane descriptors, and 6 operating variables, with median imputation and standard scaling fit strictly inside each training fold (`seed = 42`).
- **Membrane Provenance Audit (`results/tables/table1_membrane_audit.csv`):** Maps all 17 membrane designations across 641 working rows into four chemical families (`580` description-verified rows across 12 labels; `61` unverified lab-fabricated rows across 5 labels).
- **Uncertainty & Applicability Domain (`table5` & `table6`):** Evaluates 90% prediction intervals (Split Conformal, Normalized Conformal, Group-Aware Conformal, and Gaussian Process Regression) alongside Max Tanimoto similarity and standardized feature-space nearest-neighbor distances across all six splits.
- **Pipeline-Consistent TreeSHAP (`shap_grouped_steric_stability_E1_E6.csv`):** Computes TreeSHAP on preprocessed pipeline inputs (`pipe[:-1].transform(X)`), tracking collinear steric-size descriptors and `Operating Time (h)` across full-fit and held-out splits.

---

## Citation

If you use this benchmark or code in your research, please cite both the underlying dataset/paper and this repository:

```bibtex
@article{jafari2025,
  title   = {AI-assisted prediction and optimization of micropollutants removal with forward osmosis membranes},
  author  = {Jafari, M. and Tzirtzipi, C. and Aghdam, A. M. and Chahartagh, N. M. and Castro Dominguez, B.},
  journal = {Journal of Membrane Science},
  volume  = {733},
  pages   = {124346},
  year    = {2025},
  doi     = {10.1016/j.memsci.2025.124346}
}
```
