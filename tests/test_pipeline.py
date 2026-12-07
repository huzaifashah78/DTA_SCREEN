"""Lightweight unit tests for sanitization, ESM-2 windowing, scaffold split, and prediction shape."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

# Ensure project root is importable
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from featurizer import (  # noqa: E402
    ESM2_EMBEDDING_DIM,
    ESM2Featurizer,
    MORGAN_NBITS,
    compute_morgan_fp,
    featurize_pair,
)
from sanitize import (  # noqa: E402
    compute_medchem_profile,
    sanitize_ligand,
    validate_protein_sequence,
)
from train_eval import get_murcko_scaffold, scaffold_split  # noqa: E402


class TestSanitizeAndMedChem(unittest.TestCase):
    def test_smiles_desalting_and_neutralization(self) -> None:
        # Sodium acetate salt -> acetic acid
        canon, mol = sanitize_ligand("CC(=O)[O-].[Na+]")
        self.assertIsNotNone(mol)
        self.assertEqual(canon, "CC(=O)O")

        # Invalid SMILES should fail gracefully
        bad_canon, bad_mol = sanitize_ligand("INVALID_SMILES_123")
        self.assertIsNone(bad_canon)
        self.assertIsNone(bad_mol)

        empty_canon, empty_mol = sanitize_ligand("   ")
        self.assertIsNone(empty_canon)
        self.assertIsNone(empty_mol)

    def test_pains_detection_and_medchem_profile(self) -> None:
        # 5-benzylidene-rhodanine (classic PAINS motif)
        _, pains_mol = sanitize_ligand("O=C1NC(=S)SC1=Cc1ccccc1")
        self.assertIsNotNone(pains_mol)
        pains_profile = compute_medchem_profile(pains_mol)
        self.assertTrue(pains_profile["pains_alert"])
        self.assertGreater(len(pains_profile["pains_matches"]), 0)

        # Aspirin (clean, Ro5 compliant)
        _, aspirin_mol = sanitize_ligand("CC(=O)Oc1ccccc1C(=O)O")
        self.assertIsNotNone(aspirin_mol)
        aspirin_profile = compute_medchem_profile(aspirin_mol)
        self.assertFalse(aspirin_profile["pains_alert"])
        self.assertEqual(aspirin_profile["lipinski_violations"], 0)
        self.assertGreater(aspirin_profile["qed"], 0.0)
        self.assertLessEqual(aspirin_profile["qed"], 1.0)

    def test_protein_validation(self) -> None:
        fasta = ">sp|P00519|ABL1_HUMAN\nmleiclklyg\nvrqgtvslsk\n"
        valid, cleaned, _ = validate_protein_sequence(fasta)
        self.assertTrue(valid)
        self.assertEqual(cleaned, "MLEICLKLYGVRQGTVSLSK")

        # Reject ambiguous/stop residues
        valid_x, _, msg_x = validate_protein_sequence("MLEICLKLYGVRQGTVSLSKX")
        self.assertFalse(valid_x)
        self.assertIn("X", msg_x)

        valid_stop, _, _ = validate_protein_sequence("MLEICLKLYGVRQGTVSLSK*")
        self.assertFalse(valid_stop)

        # Reject short sequence (< 20 residues)
        valid_short, _, _ = validate_protein_sequence("MLEICLKLYG")
        self.assertFalse(valid_short)


class TestFeaturizerAndPipeline(unittest.TestCase):
    def test_morgan_fp_shape(self) -> None:
        _, mol = sanitize_ligand("CC(=O)Oc1ccccc1C(=O)O")
        fp = compute_morgan_fp(mol)
        self.assertEqual(fp.shape, (MORGAN_NBITS,))
        self.assertEqual(fp.dtype, np.float32)
        self.assertGreater(fp.sum(), 0.0)

    def test_esm2_windowing_and_disk_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_file = Path(tmpdir) / "protein_embeddings.pt"
            featurizer = ESM2Featurizer(cache_path=cache_file)

            short_seq = "MLEICLKLYGVRQGTVSLSKMLEICLKLYG"  # 30 aa
            short_emb = featurizer.embed_sequence(short_seq)
            self.assertEqual(short_emb.shape, (ESM2_EMBEDDING_DIM,))
            self.assertTrue(np.all(np.isfinite(short_emb)))
            self.assertTrue(cache_file.exists())

            # Long sequence (> 1022 residues) triggers sliding-window chunking
            long_seq = short_seq * 40  # 1200 aa
            long_emb = featurizer.embed_sequence(long_seq)
            self.assertEqual(long_emb.shape, (ESM2_EMBEDDING_DIM,))
            self.assertTrue(np.all(np.isfinite(long_emb)))

            # Reloading from cache should return identical vector
            featurizer_reloaded = ESM2Featurizer(cache_path=cache_file)
            cached_emb = featurizer_reloaded.embed_sequence(long_seq)
            np.testing.assert_allclose(long_emb, cached_emb, atol=1e-6)

    def test_scaffold_split_leakage_free(self) -> None:
        smiles_list = [
            "c1ccccc1",
            "Cc1ccccc1",
            "CCc1ccccc1",  # same benzene scaffold
            "c1ccc2ccccc2c1",  # naphthalene
            "c1ccncc1",  # pyridine
            "c1cncnc1",  # pyrimidine
            "C1CCCCC1",  # cyclohexane
            "c1ccc(cc1)c2ccccc2",  # biphenyl
        ]
        rows = []
        for idx, smi in enumerate(smiles_list):
            canon, mol = sanitize_ligand(smi)
            rows.append({"canonical_smiles": canon, "scaffold": get_murcko_scaffold(mol), "Y": float(idx)})
        df = pd.DataFrame(rows)
        train_df, val_df, test_df = scaffold_split(df, frac_train=0.5, frac_val=0.25, frac_test=0.25, seed=42)

        train_scaf = set(train_df["scaffold"])
        val_scaf = set(val_df["scaffold"])
        test_scaf = set(test_df["scaffold"])
        self.assertTrue(train_scaf.isdisjoint(val_scaf))
        self.assertTrue(train_scaf.isdisjoint(test_scaf))
        self.assertTrue(val_scaf.isdisjoint(test_scaf))

    def test_end_to_end_prediction_shape(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_file = Path(tmpdir) / "protein_embeddings.pt"
            featurizer = ESM2Featurizer(cache_path=cache_file)
            _, mol = sanitize_ligand("CC(=O)Oc1ccccc1C(=O)O")
            seq = "MLEICLKLYGVRQGTVSLSKMLEICLKLYG"

            vec = featurize_pair(mol, seq, protein_featurizer=featurizer)
            self.assertEqual(vec.shape, (MORGAN_NBITS + ESM2_EMBEDDING_DIM,))

            # Fit a lightweight XGBRegressor and check prediction shape
            rng = np.random.default_rng(0)
            X_dummy = rng.normal(size=(8, MORGAN_NBITS + ESM2_EMBEDDING_DIM)).astype(np.float32)
            y_dummy = rng.uniform(5.0, 9.0, size=(8,)).astype(np.float32)
            model = XGBRegressor(n_estimators=5, max_depth=2, random_state=0)
            model.fit(X_dummy, y_dummy)

            pred = model.predict(vec.reshape(1, -1))
            self.assertEqual(pred.shape, (1,))
            self.assertTrue(np.isfinite(pred[0]))


if __name__ == "__main__":
    unittest.main()
