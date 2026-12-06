"""Dynamic catalog of 1,000+ human target proteins (UniProt) and 1,000+ ligands (ChEMBL) for DTA screening."""

from __future__ import annotations

import json
import random
from pathlib import Path

import requests
import streamlit as st

CATALOG_PATH = Path("artifacts/random_catalog.json")

# Fallback seed pairs if offline during first boot
FALLBACK_LIGANDS = [
    {"name": "Imatinib", "smiles": "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1", "category": "Pro"},
    {"name": "Gefitinib", "smiles": "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1", "category": "Pro"},
    {"name": "Aspirin", "smiles": "CC(=O)OC1=CC=CC=C1C(=O)O", "category": "Beginner"},
    {"name": "Caffeine", "smiles": "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "category": "Beginner"},
]

FALLBACK_PROTEINS = [
    {"uniprot": "P00519", "name": "ABL1 Tyrosine-protein kinase", "category": "Pro"},
    {"uniprot": "P00533", "name": "EGFR Epidermal growth factor receptor", "category": "Pro"},
    {"uniprot": "P35354", "name": "COX-2 Prostaglandin G/H synthase 2", "category": "Beginner"},
    {"uniprot": "P29274", "name": "ADORA2A Adenosine receptor A2a", "category": "Beginner"},
]

_BEGINNER_TARGET_KEYWORDS = (
    "adenosine",
    "prostaglandin",
    "cyclooxygenase",
    "cox-2",
    "albumin",
    "hemoglobin",
    "insulin",
    "dopamine",
    "serotonin",
    "histamine",
    "adrenergic",
    "muscarinic",
)


def _fetch_uniprot_proteins(target_count: int = 1200) -> list[dict[str, str]]:
    """Fetch 1,200+ reviewed human proteins (kinases, GPCRs, enzymes) from UniProt REST API."""
    proteins: list[dict[str, str]] = []
    url = (
        "https://rest.uniprot.org/uniprotkb/search?"
        "query=(organism_id:9606)+AND+(reviewed:true)+AND+(keyword:KW-0418+OR+keyword:KW-0675+OR+keyword:KW-0256)"
        "&fields=accession,gene_primary,protein_name"
        "&format=json&size=500"
    )
    try:
        while url and len(proteins) < target_count:
            resp = requests.get(url, timeout=20)
            if resp.status_code != 200:
                break
            data = resp.json()
            for entry in data.get("results", []):
                acc = entry.get("primaryAccession", "")
                genes = entry.get("genes", [])
                gene_name = genes[0].get("geneName", {}).get("value", "") if genes else ""
                prot_desc = (
                    entry.get("proteinDescription", {})
                    .get("recommendedName", {})
                    .get("fullName", {})
                    .get("value", "Human Target Protein")
                )
                label = f"{gene_name} — {prot_desc}" if gene_name else prot_desc
                is_beginner = any(kw in label.lower() for kw in _BEGINNER_TARGET_KEYWORDS)
                proteins.append(
                    {
                        "uniprot": acc,
                        "name": label[:85],
                        "category": "Beginner" if is_beginner else "Pro",
                    }
                )
            link_header = resp.headers.get("Link", "")
            if 'rel="next"' in link_header:
                url = link_header.split(";")[0].strip("<> ")
            else:
                url = ""
    except Exception:
        pass
    return proteins


def _fetch_chembl_ligands(target_count: int = 1200) -> list[dict[str, str]]:
    """Fetch 1,200+ approved & clinical small molecules with SMILES from ChEMBL REST API."""
    ligands: list[dict[str, str]] = []
    offset = 0
    limit = 500
    try:
        while len(ligands) < target_count:
            url = (
                f"https://www.ebi.ac.uk/chembl/api/data/molecule.json?"
                f"max_phase__gte=2&molecule_type=Small%20molecule&limit={limit}&offset={offset}"
            )
            resp = requests.get(url, timeout=20)
            if resp.status_code != 200:
                break
            molecules = resp.json().get("molecules", [])
            if not molecules:
                break
            for mol in molecules:
                structs = mol.get("molecule_structures") or {}
                smi = structs.get("canonical_smiles")
                pref_name = mol.get("pref_name") or mol.get("molecule_chembl_id")
                max_phase_raw = mol.get("max_phase", 0)
                try:
                    max_phase_val = float(max_phase_raw) if max_phase_raw is not None else 0.0
                except (TypeError, ValueError):
                    max_phase_val = 0.0
                if smi and pref_name and len(smi) < 120:
                    # Phase 4 = FDA-approved drugs
                    cat = "Beginner" if max_phase_val >= 4.0 else "Pro"
                    ligands.append(
                        {
                            "name": str(pref_name).title(),
                            "smiles": smi,
                            "category": cat,
                        }
                    )
            offset += limit
    except Exception:
        pass
    return ligands


@st.cache_resource(show_spinner="Loading drug & target catalog...")
def get_catalog() -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Load cached catalog of 1,000+ ligands and 1,000+ proteins, or build it from UniProt/ChEMBL."""
    if CATALOG_PATH.exists():
        try:
            with open(CATALOG_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            cached_ligs = data.get("ligands", [])
            cached_prots = data.get("proteins", [])
            has_beginner_lig = any(x.get("category") == "Beginner" for x in cached_ligs)
            has_beginner_prot = any(x.get("category") == "Beginner" for x in cached_prots)
            if (
                len(cached_ligs) >= 1000
                and len(cached_prots) >= 1000
                and has_beginner_lig
                and has_beginner_prot
            ):
                return cached_ligs, cached_prots
        except Exception:
            pass

    ligands = _fetch_chembl_ligands(1200)
    proteins = _fetch_uniprot_proteins(1200)

    if len(ligands) < 50:
        ligands = FALLBACK_LIGANDS
    if len(proteins) < 50:
        proteins = FALLBACK_PROTEINS

    CATALOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CATALOG_PATH, "w", encoding="utf-8") as f:
        json.dump({"ligands": ligands, "proteins": proteins}, f)

    return ligands, proteins


def sample_random_pair(
    ligands: list[dict[str, str]],
    proteins: list[dict[str, str]],
    is_pro: bool,
) -> tuple[dict[str, str], dict[str, str]]:
    """Sample a random ligand and protein tailored to Beginner or Professional mode."""
    if is_pro:
        lig_pool = ligands
        prot_pool = proteins
    else:
        lig_pool = [x for x in ligands if x.get("category") == "Beginner"] or ligands
        prot_pool = [x for x in proteins if x.get("category") == "Beginner"] or proteins

    return random.choice(lig_pool), random.choice(prot_pool)
