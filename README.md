# DTA-Screen: Drug–Target Binding Affinity (`pKd`) Predictor

**DTA-Screen** is an interactive bioinformatics web application for predicting continuous drug–target binding affinity (`pKd` and converted `Kd` in `nM`) between small-molecule ligands and reviewed human target proteins. Built with **Streamlit**, **RDKit**, **Meta ESM-2**, and **XGBoost**, it combines machine learning affinity scoring with medicinal chemistry triage, applicability domain checks, and 2D/3D molecular visualization.

---

## Key Features
- **Binding Affinity Prediction (`pKd` & `Kd`)**: Predicts binding potency by combining 2048-bit chiral Morgan fingerprints (`radius=2`) with 320-dimensional `facebook/esm2_t6_8M_UR50D` sliding-window protein embeddings.
- **Beginner & Pro Modes**: Includes a curated catalog of **1,471 small molecules** (ChEMBL `max_phase >= 2`) and **1,500 reviewed human targets** (UniProt). Beginner mode filters for FDA-approved drugs (`max_phase >= 4.0`) and common physiological targets.
- **Medicinal Chemistry & Applicability Domain**:
  - Standardizes input ligands (`rdMolStandardize`: largest fragment, uncharging, tautomer canonicalization).
  - Evaluates physicochemical properties (`MW`, `cLogP`, `HBD`, `HBA`, `TPSA`), Lipinski Rule of 5 violations, `QED`, and `PAINS` structural alerts.
  - Flags out-of-domain ligands using maximum Tanimoto similarity against the training set (`threshold = 0.30`).
- **2D & 3D Molecular Visualization**: Displays 2D RDKit molecular structures alongside interactive 3D protein structures (AlphaFold DB / RCSB PDB) and energy-minimized `ETKDGv3` ligand conformers rendered via `py3Dmol` and `stmol`.
- **Batch CSV Screening**: Supports uploading multi-pair CSV files for high-throughput virtual screening with downloadable results.

---

## Model Benchmarks
Trained and evaluated on the **Davis** kinase dataset using a leakage-free **Bemis-Murcko scaffold split** (`70% Train / 15% Validation / 15% Test`, `seed=42`):

| Metric | Score |
| :--- | :--- |
| **Test MSE** | `0.5712` |
| **Test RMSE (`pKd`)** | `0.7558` |
| **Pearson *r*** | `0.4225` |
| **Concordance Index (CI)** | `0.7249` |

### Binding Strength Thresholds
- **Strong**: `Kd < 100 nM` (`pKd > 7.0`)
- **Moderate**: `100 – 1,000 nM` (`pKd 6.0 – 7.0`)
- **Weak**: `> 1,000 nM` (`pKd < 6.0`)

---

## Tech Stack
- **Frontend & UI**: Streamlit, `py3Dmol`, `stmol`
- **Cheminformatics**: RDKit, PyTDC
- **Machine Learning & Embeddings**: XGBoost, PyTorch, Hugging Face Transformers (`ESM-2`), scikit-learn, SciPy, NumPy, Pandas

---

## Local Installation & Usage

1. **Clone the repository**:
   ```bash
   git clone [https://github.com/huzaifashah78/DTA-Screen.git](https://github.com/huzaifashah78/DTA-Screen.git)
   cd DTA-Screen
