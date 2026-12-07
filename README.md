# MolMate — Drug–Target Binding Affinity (pKd) Predictor

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![RDKit](https://img.shields.io/badge/Cheminformatics-RDKit-007A33)](https://www.rdkit.org/)
[![XGBoost](https://img.shields.io/badge/Model-XGBoost-EC6B2D)](https://xgboost.readthedocs.io/)

**MolMate** is a local bioinformatics web application for predicting continuous drug–target binding affinity (pKd and Kd in nM) between small-molecule ligands and human target proteins.

* **AI Prediction Engine:** Combines 2048-bit Morgan molecular fingerprints with 320-D ESM-2 protein embeddings inside a scaffold-split XGBoost regressor.
* **Single & Batch Screening:** Explore 1,471 ChEMBL ligands and 1,500 UniProt human proteins with one-click random sampling, custom SMILES/FASTA inputs, or multi-compound CSV screening.
* **Medicinal Chemistry & Domain Triage:** Standardizes ligands with RDKit, checks Lipinski’s Rule of 5, QED, and PAINS alerts, and flags out-of-domain predictions via Tanimoto similarity (< 0.30).
* **2D & 3D Visualization:** Displays 2D molecular diagrams alongside interactive 3D AlphaFold/PDB protein structures and ETKDGv3 ligand conformers.
* **DAVIS Scaffold-Split Benchmarks:** Test RMSE `0.7558` (pKd) · Test MSE `0.5712` · Pearson r `0.4225` · Concordance Index `0.7249` (18,144 train / 3,780 val / 3,780 test).

```bash
git clone [https://github.com/huzaifashah78/Mol_Mate.git](https://github.com/huzaifashah78/Mol_Mate.git)
cd Mol_Mate
pip install -r requirements.txt
python train_eval.py
streamlit run app.py
