"""Leakage-free Bemis-Murcko scaffold splitting, XGBoost training, evaluation, and applicability domain."""

from __future__ import annotations

import json
import logging
import pickle
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.stats import pearsonr
from sklearn.metrics import mean_squared_error
from xgboost import XGBRegressor

from featurizer import ESM2Featurizer, compute_morgan_fp, compute_morgan_fp_bitvect
from sanitize import sanitize_ligand, validate_protein_sequence

logger = logging.getLogger(__name__)

ARTIFACTS_DIR = Path("artifacts")
MODEL_PATH = ARTIFACTS_DIR / "dta_xgb_model.json"
TRAIN_FPS_PATH = ARTIFACTS_DIR / "train_fps.pkl"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"
OOD_TANIMOTO_THRESHOLD = 0.30


def get_murcko_scaffold(mol: Chem.Mol) -> str:
    """Return the canonical Bemis-Murcko scaffold SMILES for an RDKit Mol."""
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    return Chem.MolToSmiles(scaffold, canonical=True)


def scaffold_split(
    df: pd.DataFrame,
    scaffold_col: str = "scaffold",
    frac_train: float = 0.70,
    frac_val: float = 0.15,
    frac_test: float = 0.15,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a DataFrame by Bemis-Murcko scaffold without scaffold leakage."""
    if not np.isclose(frac_train + frac_val + frac_test, 1.0):
        raise ValueError("Split fractions must sum to 1.0.")

    groups: dict[str, list[int]] = {}
    for idx, scaffold in zip(df.index, df[scaffold_col]):
        groups.setdefault(scaffold, []).append(idx)

    scaffold_keys = list(groups.keys())
    rng = np.random.default_rng(seed)
    rng.shuffle(scaffold_keys)

    n_total = len(df)
    train_cutoff = int(frac_train * n_total)
    val_cutoff = int((frac_train + frac_val) * n_total)

    train_idx: list[int] = []
    val_idx: list[int] = []
    test_idx: list[int] = []

    for key in scaffold_keys:
        idxs = groups[key]
        if len(train_idx) < train_cutoff:
            train_idx.extend(idxs)
        elif len(train_idx) + len(val_idx) < val_cutoff:
            val_idx.extend(idxs)
        else:
            test_idx.extend(idxs)

    return (
        df.loc[train_idx].reset_index(drop=True),
        df.loc[val_idx].reset_index(drop=True),
        df.loc[test_idx].reset_index(drop=True),
    )


def concordance_index(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute the Concordance Index (CI) for continuous binding affinity predictions."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    total_pairs = 0.0
    concordant = 0.0

    for i in range(len(y_true)):
        mask = y_true > y_true[i]
        if not np.any(mask):
            continue
        total_pairs += float(np.sum(mask))
        pred_diff = y_pred[mask] - y_pred[i]
        concordant += float(np.sum(pred_diff > 0.0)) + 0.5 * float(np.sum(pred_diff == 0.0))

    if total_pairs == 0.0:
        return 0.0
    return concordant / total_pairs


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MSE, RMSE, Pearson r, and Concordance Index."""
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r_val, _ = pearsonr(y_true, y_pred)
    ci = concordance_index(y_true, y_pred)
    return {
        "mse": round(mse, 4),
        "rmse": round(rmse, 4),
        "pearson_r": round(float(r_val), 4),
        "concordance_index": round(float(ci), 4),
    }


def compute_max_tanimoto(
    query_mol: Chem.Mol,
    train_fps: list[DataStructs.ExplicitBitVect],
) -> tuple[float, str]:
    """Compute Max Tanimoto similarity against training-set fingerprints."""
    if not train_fps:
        return 0.0, "Out-of-Domain (High Uncertainty)"
    query_fp = compute_morgan_fp_bitvect(query_mol)
    sims = DataStructs.BulkTanimotoSimilarity(query_fp, train_fps)
    max_sim = float(max(sims)) if sims else 0.0
    if max_sim < OOD_TANIMOTO_THRESHOLD:
        return max_sim, "Out-of-Domain (High Uncertainty)"
    return max_sim, "In-Domain"


def load_and_prepare_davis() -> pd.DataFrame:
    """Load DAVIS from PyTDC, convert Kd to pKd, and sanitize ligands/proteins."""
    from tdc.multi_pred import DTI

    logger.info("Loading DAVIS dataset from PyTDC...")
    data = DTI(name="DAVIS")
    data.convert_to_log(form="binding")
    df = data.get_data()

    # Sanitize unique SMILES once for speed
    unique_smiles = df["Drug"].dropna().unique()
    smiles_map: dict[str, tuple[Optional[str], Optional[Chem.Mol], Optional[str]]] = {}
    for smi in unique_smiles:
        canon, mol = sanitize_ligand(smi)
        if canon is not None and mol is not None:
            smiles_map[smi] = (canon, mol, get_murcko_scaffold(mol))
        else:
            smiles_map[smi] = (None, None, None)

    # Validate unique protein sequences once
    unique_targets = df["Target"].dropna().unique()
    target_map: dict[str, Optional[str]] = {}
    for seq in unique_targets:
        is_valid, cleaned, _ = validate_protein_sequence(seq)
        target_map[seq] = cleaned if is_valid else None

    df["canonical_smiles"] = df["Drug"].map(lambda s: smiles_map.get(s, (None, None, None))[0])
    df["mol"] = df["Drug"].map(lambda s: smiles_map.get(s, (None, None, None))[1])
    df["scaffold"] = df["Drug"].map(lambda s: smiles_map.get(s, (None, None, None))[2])
    df["clean_target"] = df["Target"].map(lambda t: target_map.get(t))

    before = len(df)
    df = df.dropna(subset=["canonical_smiles", "mol", "scaffold", "clean_target", "Y"]).reset_index(drop=True)
    logger.info("Sanitized DAVIS dataset: kept %d / %d rows.", len(df), before)
    return df


def build_feature_matrix(
    df: pd.DataFrame,
    protein_featurizer: ESM2Featurizer,
) -> tuple[np.ndarray, np.ndarray]:
    """Build concatenated [Morgan_FP (2048) + ESM2_Emb (320)] feature matrix X and target y."""
    unique_mols = {
        smi: compute_morgan_fp(mol)
        for smi, mol in zip(df["canonical_smiles"], df["mol"])
    }
    drug_fps = np.vstack([unique_mols[smi] for smi in df["canonical_smiles"]]).astype(np.float32)
    prot_embs = protein_featurizer.embed_batch(df["clean_target"].tolist(), persist=True)
    X = np.hstack([drug_fps, prot_embs]).astype(np.float32)
    y = df["Y"].to_numpy(dtype=np.float32)
    return X, y


def train_and_evaluate(
    artifacts_dir: Path | str = ARTIFACTS_DIR,
    seed: int = 42,
) -> dict[str, Any]:
    """Run full leakage-free training, evaluation, and artifact persistence."""
    artifacts_path = Path(artifacts_dir)
    artifacts_path.mkdir(parents=True, exist_ok=True)

    df = load_and_prepare_davis()
    train_df, val_df, test_df = scaffold_split(df, seed=seed)

    logger.info(
        "Scaffold split sizes — Train: %d, Val: %d, Test: %d",
        len(train_df),
        len(val_df),
        len(test_df),
    )

    protein_featurizer = ESM2Featurizer()
    X_train, y_train = build_feature_matrix(train_df, protein_featurizer)
    X_val, y_val = build_feature_matrix(val_df, protein_featurizer)
    X_test, y_test = build_feature_matrix(test_df, protein_featurizer)

    model = XGBRegressor(
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=seed,
        n_jobs=-1,
        tree_method="hist",
        eval_metric="rmse",
        early_stopping_rounds=50,
    )

    logger.info("Training XGBRegressor with early stopping on validation split...")
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        verbose=50,
    )

    test_preds = model.predict(X_test)
    metrics = evaluate_predictions(y_test, test_preds)
    metrics["best_iteration"] = int(model.best_iteration)
    metrics["train_size"] = len(train_df)
    metrics["val_size"] = len(val_df)
    metrics["test_size"] = len(test_df)

    logger.info("Test Evaluation Metrics: %s", json.dumps(metrics, indent=2))

    # Save trained XGBoost model
    model_file = artifacts_path / "dta_xgb_model.json"
    model.save_model(str(model_file))

    # Save unique training-set Morgan fingerprints for Applicability Domain
    unique_train_mols = dict(zip(train_df["canonical_smiles"], train_df["mol"]))
    train_fps = [compute_morgan_fp_bitvect(mol) for mol in unique_train_mols.values()]
    fps_file = artifacts_path / "train_fps.pkl"
    with open(fps_file, "wb") as f:
        pickle.dump(train_fps, f)

    metrics_file = artifacts_path / "metrics.json"
    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return metrics


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    results = train_and_evaluate()
    print("Training complete. Test metrics:")
    print(json.dumps(results, indent=2))
