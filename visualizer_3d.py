"""Modular 3D protein structure fetcher (AlphaFold DB / RCSB PDB) and RDKit ligand conformer renderer."""

from __future__ import annotations

import logging
from typing import Optional

import py3Dmol
import requests
from rdkit import Chem
from rdkit.Chem import AllChem

logger = logging.getLogger(__name__)

REQUEST_TIMEOUT = 15


def fetch_alphafold_pdb(uniprot_id: str) -> Optional[str]:
    """Fetch predicted 3D protein structure (PDB format) from AlphaFold DB for a UniProt ID."""
    uid = uniprot_id.strip().upper()
    if not uid:
        return None

    api_url = f"https://alphafold.ebi.ac.uk/api/prediction/{uid}"
    try:
        resp = requests.get(api_url, timeout=REQUEST_TIMEOUT)
        if resp.status_code == 200:
            entries = resp.json()
            if isinstance(entries, list) and entries:
                pdb_url = entries[0].get("pdbUrl")
                if pdb_url:
                    pdb_resp = requests.get(pdb_url, timeout=REQUEST_TIMEOUT)
                    if pdb_resp.status_code == 200 and "ATOM" in pdb_resp.text:
                        return pdb_resp.text
    except Exception as exc:
        logger.warning("AlphaFold API lookup failed for %s: %s", uid, exc)

    # Fallback direct URL
    for version in ("v4", "v3", "v2"):
        fallback_url = f"https://alphafold.ebi.ac.uk/files/AF-{uid}-F1-model_{version}.pdb"
        try:
            pdb_resp = requests.get(fallback_url, timeout=REQUEST_TIMEOUT)
            if pdb_resp.status_code == 200 and "ATOM" in pdb_resp.text:
                return pdb_resp.text
        except Exception:
            continue
    return None


def fetch_rcsb_pdb(pdb_id: str) -> Optional[str]:
    """Fetch experimental 3D protein structure (PDB format) from RCSB PDB."""
    pid = pdb_id.strip().upper()
    if not pid:
        return None

    url = f"https://files.rcsb.org/download/{pid}.pdb"
    try:
        resp = requests.get(url, timeout=REQUEST_TIMEOUT)
        if resp.status_code == 200 and "ATOM" in resp.text:
            return resp.text
    except Exception as exc:
        logger.warning("RCSB PDB fetch failed for %s: %s", pid, exc)
    return None


def generate_3d_ligand_molblock(mol: Chem.Mol) -> Optional[str]:
    """Generate an energy-minimized 3D conformer MolBlock for an RDKit Mol."""
    if mol is None:
        return None

    try:
        mol_3d = Chem.AddHs(Chem.Mol(mol))
        params = AllChem.ETKDGv3()
        params.randomSeed = 42
        status = AllChem.EmbedMolecule(mol_3d, params)
        if status != 0:
            params.useRandomCoords = True
            status = AllChem.EmbedMolecule(mol_3d, params)
            if status != 0:
                return None

        if AllChem.MMFFHasAllMoleculeParams(mol_3d):
            AllChem.MMFFOptimizeMolecule(mol_3d, maxIters=200)
        else:
            AllChem.UFFOptimizeMolecule(mol_3d, maxIters=200)

        return Chem.MolToMolBlock(mol_3d)
    except Exception as exc:
        logger.warning("3D conformer generation failed: %s", exc)
        return None


def build_protein_view(
    pdb_text: str,
    width: int = 520,
    height: int = 420,
    color_scheme: str = "spectrum",
) -> py3Dmol.view:
    """Create a py3Dmol 3D cartoon view of a protein structure."""
    view = py3Dmol.view(width=width, height=height)
    view.addModel(pdb_text, "pdb")
    view.setStyle({"cartoon": {"color": color_scheme}})
    view.setBackgroundColor("#0e1117")
    view.zoomTo()
    return view


def build_ligand_view(
    mol_block: str,
    width: int = 520,
    height: int = 420,
) -> py3Dmol.view:
    """Create a py3Dmol 3D stick+ball view of a ligand conformer."""
    view = py3Dmol.view(width=width, height=height)
    view.addModel(mol_block, "sdf")
    view.setStyle({"stick": {"radius": 0.18}, "sphere": {"scale": 0.25}})
    view.setBackgroundColor("#0e1117")
    view.zoomTo()
    return view
