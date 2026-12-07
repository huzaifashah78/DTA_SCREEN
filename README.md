\# MolMate: Drug–Target Binding Affinity (`pKd`) Predictor



A local bioinformatics web application for predicting continuous drug–target binding affinity (`pKd` and converted `Kd` in `nM`) between small-molecule ligands and reviewed human target proteins. Built with Streamlit, RDKit, ESM-2, and XGBoost.



\## Key Features

\- \*\*Binding Affinity Prediction\*\*: Predicts `pKd` and `Kd` (`nM`) using 2048-bit chiral Morgan fingerprints (`radius=2`) concatenated with 320-D `facebook/esm2\_t6\_8M\_UR50D` sliding-window protein embeddings.

\- \*\*Beginner \& Pro Modes\*\*: Curated catalog of 1,471 small molecules (ChEMBL `max\_phase >= 2`) and 1,500 reviewed human proteins (UniProt), filtering for FDA-approved drugs (`max\_phase >= 4.0`) and common targets in Beginner mode.

\- \*\*Medicinal Chemistry \& Applicability Domain\*\*: Standardizes ligands (`rdMolStandardize`), profiles Lipinski Rule of 5, QED, and PAINS alerts, and flags out-of-domain predictions via Tanimoto similarity (`threshold = 0.30`).

\- \*\*2D \& 3D Molecular Visualization\*\*: Renders 2D RDKit ligand depictions alongside interactive 3D protein structures (AlphaFold DB / RCSB PDB) and energy-minimized `ETKDGv3` ligand conformers via `py3Dmol` and `stmol`.

\- \*\*Batch Screening\*\*: Supports multi-pair CSV upload and downloadable prediction results.



\## Model Benchmarks (Davis Dataset — Bemis-Murcko Scaffold Split)

\- \*\*Split Sizes\*\*: `18,144` Train / `3,780` Validation / `3,780` Test (`seed=42`)

\- \*\*Test MSE\*\*: `0.5712`

\- \*\*Test RMSE\*\*: `0.7558` (`pKd`)

\- \*\*Pearson r\*\*: `0.4225`

\- \*\*Concordance Index (CI)\*\*: `0.7249`



\## Installation \& Usage



\## Installation \& Usage



1\. \*\*Clone the repository and install dependencies\*\* (Python 3.11+ recommended):

&#x20;  ```bash

&#x20;  git clone \[https://github.com/huzaifashah78/DTA-Screen.git](https://github.com/huzaifashah78/DTA-Screen.git)

&#x20;  cd DTA-Screen

&#x20;  pip install -r requirements.txt

