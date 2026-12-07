"""Biochemical sanitization, validation, and medicinal chemistry profiling."""

from __future__ import annotations

import logging
from typing import Any, Optional

from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, FilterCatalog, Lipinski, QED, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

logger = logging.getLogger(__name__)

STANDARD_AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWY")
AMBIGUOUS_OR_STOP_RESIDUES = frozenset("XBZ*")
MIN_PROTEIN_LENGTH = 20

# Module-level reusable RDKit standardization & PAINS objects
_LARGEST_FRAGMENT_CHOOSER = rdMolStandardize.LargestFragmentChooser()
_UNCHARGER = rdMolStandardize.Uncharger()
_TAUTOMER_ENUMERATOR = rdMolStandardize.TautomerEnumerator()

_PAINS_PARAMS = FilterCatalog.FilterCatalogParams()
_PAINS_PARAMS.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
_PAINS_CATALOG = FilterCatalog.FilterCatalog(_PAINS_PARAMS)


def sanitize_ligand(smiles: str) -> tuple[Optional[str], Optional[Chem.Mol]]:
    """Sanitize a ligand SMILES string using RDKit MolStandardize.

    Performs salt/counterion removal (LargestFragmentChooser), charge
    neutralization (Uncharger), and tautomer canonicalization
    (TautomerEnumerator).

    Args:
        smiles: Input SMILES string.

    Returns:
        Tuple of ``(canonical_smiles, rdkit_mol)``. Returns ``(None, None)``
        if the input is invalid or cannot be sanitized.
    """
    if not isinstance(smiles, str) or not smiles.strip():
        return None, None

    RDLogger.DisableLog("rdApp.*")
    try:
        mol = Chem.MolFromSmiles(smiles.strip())
        if mol is None:
            return None, None

        mol = rdMolStandardize.Cleanup(mol)
        mol = _LARGEST_FRAGMENT_CHOOSER.choose(mol)
        mol = _UNCHARGER.uncharge(mol)
        mol = _TAUTOMER_ENUMERATOR.Canonicalize(mol)

        canonical_smiles = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        clean_mol = Chem.MolFromSmiles(canonical_smiles)
        if clean_mol is None:
            return None, None
        return canonical_smiles, clean_mol
    except Exception as exc:
        logger.debug("Ligand sanitization failed for %r: %s", smiles, exc)
        return None, None
    finally:
        RDLogger.EnableLog("rdApp.*")


def compute_medchem_profile(mol: Chem.Mol) -> dict[str, Any]:
    """Compute medicinal chemistry descriptors, Lipinski Ro5, QED, and PAINS alerts.

    Args:
        mol: Validated RDKit ``Mol`` object.

    Returns:
        Dictionary containing MW, cLogP, HBD, HBA, TPSA, Lipinski violation
        count, QED score, and PAINS alert status/descriptions.
    """
    if mol is None:
        raise ValueError("Cannot compute medicinal chemistry profile for None molecule.")

    mw = float(Descriptors.MolWt(mol))
    clogp = float(Descriptors.MolLogP(mol))
    hbd = int(Lipinski.NumHDonors(mol))
    hba = int(Lipinski.NumHAcceptors(mol))
    tpsa = float(rdMolDescriptors.CalcTPSA(mol))

    lipinski_violations = sum(
        [
            mw > 500.0,
            clogp > 5.0,
            hbd > 5,
            hba > 10,
        ]
    )

    qed_score = float(QED.qed(mol))

    pains_matches = _PAINS_CATALOG.GetMatches(mol)
    pains_descriptions = [match.GetDescription() for match in pains_matches]

    return {
        "mw": round(mw, 2),
        "clogp": round(clogp, 2),
        "hbd": hbd,
        "hba": hba,
        "tpsa": round(tpsa, 2),
        "lipinski_violations": lipinski_violations,
        "lipinski_pass": lipinski_violations <= 1,
        "qed": round(qed_score, 3),
        "pains_alert": len(pains_descriptions) > 0,
        "pains_matches": pains_descriptions,
    }


def validate_protein_sequence(seq: str) -> tuple[bool, str, str]:
    """Validate and clean a protein amino acid sequence.

    Strips FASTA headers, removes whitespace, uppercases the sequence, checks
    for ambiguous/stop or non-standard residues, and enforces a minimum length
    of 20 residues.

    Args:
        seq: Raw protein sequence or FASTA-formatted string.

    Returns:
        Tuple of ``(is_valid, cleaned_sequence, message)``.
    """
    if not isinstance(seq, str) or not seq.strip():
        return False, "", "Protein sequence is empty."

    lines = [
        line.strip()
        for line in seq.strip().splitlines()
        if line.strip() and not line.strip().startswith(">")
    ]
    cleaned = "".join(lines).replace(" ", "").upper()

    if len(cleaned) < MIN_PROTEIN_LENGTH:
        return (
            False,
            cleaned,
            f"Protein sequence is too short ({len(cleaned)} residues; minimum is {MIN_PROTEIN_LENGTH}).",
        )

    invalid_chars = sorted(set(cleaned) - STANDARD_AMINO_ACIDS)
    if invalid_chars:
        non_letter = [c for c in invalid_chars if not c.isalpha() and c != "*"]
        if non_letter:
            return (
                False,
                cleaned,
                "Invalid protein sequence: contains non-amino-acid characters "
                f"({', '.join(non_letter)}). Paste a FASTA/amino-acid sequence or a UniProt ID (e.g. P00519).",
            )
        ambiguous_found = [c for c in invalid_chars if c in AMBIGUOUS_OR_STOP_RESIDUES]
        if ambiguous_found:
            return (
                False,
                cleaned,
                f"Sequence contains ambiguous/stop residues: {', '.join(invalid_chars)}. "
                "Only the 20 standard amino acids (ACDEFGHIKLMNPQRSTVWY) are allowed.",
            )
        return (
            False,
            cleaned,
            f"Sequence contains non-standard characters: {', '.join(invalid_chars)}. "
            "Only the 20 standard amino acids (ACDEFGHIKLMNPQRSTVWY) are allowed.",
        )

    return True, cleaned, f"Valid protein sequence ({len(cleaned)} residues)."
