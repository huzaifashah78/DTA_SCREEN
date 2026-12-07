# 🧬 MolMate: Drug–Target Binding Affinity ($pK_d$) Predictor

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![RDKit](https://img.shields.io/badge/Cheminformatics-RDKit-007A33)](https://www.rdkit.org/)
[![XGBoost](https://img.shields.io/badge/Model-XGBoost-EC6B2D)](https://xgboost.readthedocs.io/)

**MolMate** is a local bioinformatics web application for predicting continuous drug–target binding affinity ($pK_d$ and converted $K_d$ in nM) between small-molecule ligands and reviewed human target proteins. Built with Streamlit, RDKit, ESM-2, and XGBoost, it provides single-pair screening across a curated catalog of **1,471 small molecules** (ChEMBL `max_phase >= 2`) and **1,500 reviewed human proteins** (UniProtKB) with one-click random sampling, custom SMILES/UniProt/FASTA inputs, and multi-compound batch CSV screening. The pipeline concatenates 2048-bit chiral Morgan fingerprints (`radius=2`) with 320-D `facebook/esm2_t6_8M_UR50D` sliding-window protein embeddings, standardizes chemical structures via RDKit `rdMolStandardize`, profiles Lipinski’s Rule of 5, QED drug-likeness, and PAINS alerts, flags out-of-domain predictions using Tanimoto similarity (`threshold = 0.30`), and renders 2D RDKit depictions alongside interactive 3D protein structures (AlphaFold DB / RCSB PDB) and energy-minimized ETKDGv3 ligand conformers via `py3Dmol` and `stmol`. Evaluated on the **DAVIS dataset** under a strict Bemis–Murcko scaffold split (`seed=42`; 18,144 Train / 3,780 Validation / 3,780 Test), the model achieves a **Test RMSE of `0.7558` ($pK_d$)**, **Test MSE of `0.5712`**, **Pearson $r$ of `0.4225`**, and a **Concordance Index (CI) of `0.7249`**.

```bash
git clone [https://github.com/huzaifashah78/Mol_Mate.git](https://github.com/huzaifashah78/Mol_Mate.git)
cd Mol_Mate
pip install -r requirements.txt
python train_eval.py
streamlit run app.py
