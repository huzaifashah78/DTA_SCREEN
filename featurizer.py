"""Molecular fingerprint extraction and cached ESM-2 protein embeddings."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import torch
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from transformers import AutoModel, AutoTokenizer

logger = logging.getLogger(__name__)

ESM2_MODEL_NAME = "facebook/esm2_t6_8M_UR50D"
ESM2_EMBEDDING_DIM = 320
ESM2_MAX_RESIDUES = 1022
ESM2_WINDOW_STRIDE = 512
MORGAN_RADIUS = 2
MORGAN_NBITS = 2048

DEFAULT_CACHE_PATH = Path("cache/protein_embeddings.pt")

_MORGAN_GENERATOR = rdFingerprintGenerator.GetMorganGenerator(
    radius=MORGAN_RADIUS,
    fpSize=MORGAN_NBITS,
    includeChirality=True,
)


def get_device() -> torch.device:
    """Auto-detect the best available PyTorch compute device."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def compute_morgan_fp_bitvect(mol: Chem.Mol) -> DataStructs.ExplicitBitVect:
    """Compute a 2048-bit Morgan fingerprint BitVect (radius=2, chirality=True)."""
    if mol is None:
        raise ValueError("Cannot compute Morgan fingerprint for None molecule.")
    return _MORGAN_GENERATOR.GetFingerprint(mol)


def compute_morgan_fp(mol: Chem.Mol) -> np.ndarray:
    """Compute a 2048-bit Morgan fingerprint as a float32 NumPy array."""
    bitvect = compute_morgan_fp_bitvect(mol)
    arr = np.zeros((MORGAN_NBITS,), dtype=np.float32)
    DataStructs.ConvertToNumpyArray(bitvect, arr)
    return arr


def hash_sequence(seq: str) -> str:
    """Return the SHA-256 hex digest of an uppercase protein sequence."""
    return hashlib.sha256(seq.strip().upper().encode("utf-8")).hexdigest()


class ESM2Featurizer:
    """Lazy-loading ESM-2 protein embedder with sliding-window pooling and disk cache."""

    def __init__(
        self,
        model_name: str = ESM2_MODEL_NAME,
        cache_path: Path | str = DEFAULT_CACHE_PATH,
        device: Optional[torch.device] = None,
    ) -> None:
        self.model_name = model_name
        self.cache_path = Path(cache_path)
        self.device = device or get_device()
        self._tokenizer = None
        self._model = None
        self._cache: dict[str, np.ndarray] = self._load_cache()

    def _load_cache(self) -> dict[str, np.ndarray]:
        if not self.cache_path.exists():
            return {}
        try:
            raw = torch.load(self.cache_path, map_location="cpu", weights_only=True)
            cache: dict[str, np.ndarray] = {}
            for k, v in raw.items():
                if isinstance(v, torch.Tensor):
                    cache[k] = v.detach().cpu().numpy().astype(np.float32)
                else:
                    cache[k] = np.asarray(v, dtype=np.float32)
            return cache
        except Exception as exc:
            logger.warning("Failed to load embedding cache from %s: %s", self.cache_path, exc)
            return {}

    def save_cache(self) -> None:
        """Persist the in-memory protein embedding cache to disk."""
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        tensor_cache = {k: torch.from_numpy(v) for k, v in self._cache.items()}
        torch.save(tensor_cache, self.cache_path)

    def _ensure_model_loaded(self) -> None:
        if self._model is not None and self._tokenizer is not None:
            return
        logger.info("Loading %s on device=%s", self.model_name, self.device)
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModel.from_pretrained(self.model_name)
        self._model.to(self.device)
        self._model.eval()

    @torch.inference_mode()
    def _embed_window(self, window_seq: str) -> np.ndarray:
        """Return per-residue embeddings of shape (len(window_seq), 320)."""
        self._ensure_model_loaded()
        encoded = self._tokenizer(
            window_seq,
            return_tensors="pt",
            add_special_tokens=True,
            truncation=False,
        )
        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded["attention_mask"].to(self.device)

        outputs = self._model(input_ids=input_ids, attention_mask=attention_mask)
        hidden = outputs.last_hidden_state.squeeze(0)  # (L + 2, 320)

        # Exclude <cls> (index 0) and <eos> (last non-pad token)
        seq_len = int(attention_mask.sum().item())
        residue_embeddings = hidden[1 : seq_len - 1]
        return residue_embeddings.detach().cpu().numpy().astype(np.float32)

    def embed_sequence(self, seq: str, persist: bool = True) -> np.ndarray:
        """Compute or retrieve cached 320-D ESM-2 embedding for a protein sequence."""
        clean_seq = seq.strip().upper()
        if not clean_seq:
            raise ValueError("Protein sequence cannot be empty.")

        seq_hash = hash_sequence(clean_seq)
        if seq_hash in self._cache:
            return self._cache[seq_hash]

        if len(clean_seq) <= ESM2_MAX_RESIDUES:
            residue_embs = self._embed_window(clean_seq)
            pooled = residue_embs.mean(axis=0).astype(np.float32)
        else:
            # Sliding-window chunking with per-residue averaging across overlaps
            accum = np.zeros((len(clean_seq), ESM2_EMBEDDING_DIM), dtype=np.float32)
            counts = np.zeros((len(clean_seq), 1), dtype=np.float32)

            starts = list(range(0, len(clean_seq) - ESM2_MAX_RESIDUES + 1, ESM2_WINDOW_STRIDE))
            last_start = len(clean_seq) - ESM2_MAX_RESIDUES
            if starts[-1] != last_start:
                starts.append(last_start)

            for start in starts:
                end = start + ESM2_MAX_RESIDUES
                window_embs = self._embed_window(clean_seq[start:end])
                accum[start:end] += window_embs
                counts[start:end] += 1.0

            per_residue = accum / np.maximum(counts, 1.0)
            pooled = per_residue.mean(axis=0).astype(np.float32)

        self._cache[seq_hash] = pooled
        if persist:
            self.save_cache()
        return pooled

    def embed_batch(self, sequences: Iterable[str], persist: bool = True) -> np.ndarray:
        """Embed an iterable of protein sequences, caching unique entries."""
        unique_seqs = list(dict.fromkeys(s.strip().upper() for s in sequences))
        added = False
        for seq in unique_seqs:
            if hash_sequence(seq) not in self._cache:
                self.embed_sequence(seq, persist=False)
                added = True
        if added and persist:
            self.save_cache()

        return np.vstack([self._cache[hash_sequence(s)] for s in sequences]).astype(np.float32)


def featurize_pair(
    mol: Chem.Mol,
    protein_seq: str,
    protein_featurizer: Optional[ESM2Featurizer] = None,
) -> np.ndarray:
    """Concatenate 2048-bit Morgan FP and 320-D ESM-2 embedding into a 2368-D vector."""
    if protein_featurizer is None:
        protein_featurizer = ESM2Featurizer()
    fp = compute_morgan_fp(mol)
    prot_emb = protein_featurizer.embed_sequence(protein_seq)
    return np.concatenate([fp, prot_emb], axis=0).astype(np.float32)
