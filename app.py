"""Drug-Target Affinity (pKd) Predictor."""

from __future__ import annotations

import json
import pickle
import re
from typing import Any, Optional

import numpy as np
import pandas as pd
import requests
import streamlit as st
from rdkit.Chem import Draw
from stmol import showmol
from xgboost import XGBRegressor

from featurizer import ESM2Featurizer, compute_morgan_fp
from library_catalog import get_catalog, sample_random_pair
from sanitize import compute_medchem_profile, sanitize_ligand, validate_protein_sequence
from train_eval import METRICS_PATH, MODEL_PATH, TRAIN_FPS_PATH, compute_max_tanimoto
from visualizer_3d import build_protein_view, fetch_alphafold_pdb

st.set_page_config(page_title="MolMate", layout="wide")

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    code, pre, .mono {
        font-family: 'IBM Plex Mono', ui-monospace, monospace !important;
    }

    #MainMenu, footer {visibility: hidden;}
    header[data-testid="stHeader"] {background: transparent;}

    .stApp {
        background-color: #0a0f1a;
        color: #f8fafc;
    }
    .block-container {
        max-width: 1180px;
        padding-top: 1.5rem;
        padding-bottom: 3rem;
    }

    /* Top nav bar */
    .nav-brand {
        display: flex;
        align-items: center;
        gap: 0.65rem;
        padding-top: 0.2rem;
    }
    .nav-logo {
        width: 28px;
        height: 28px;
        border-radius: 6px;
        background: #3b82f6;
        color: #ffffff;
        font-weight: 700;
        font-size: 0.9rem;
        display: inline-flex;
        align-items: center;
        justify-content: center;
    }
    .nav-name {
        font-size: 0.98rem;
        font-weight: 600;
        color: #f8fafc;
    }

    /* Hero header */
    .hero-kicker {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.72rem;
        letter-spacing: 0.08em;
        color: #3b82f6;
        margin: 0.9rem 0 0.3rem 0;
    }
    .hero-kicker span {
        color: #64748b;
        letter-spacing: normal;
    }
    .hero-title {
        font-size: 2.25rem;
        font-weight: 700;
        letter-spacing: -0.025em;
        color: #f8fafc;
        margin: 0 0 0.35rem 0;
        line-height: 1.15;
    }
    .hero-sub {
        font-size: 0.92rem;
        color: #94a3b8;
        margin: 0 0 1.4rem 0;
        max-width: 560px;
        line-height: 1.5;
    }

    /* Bordered cards */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #111827;
        border: 1px solid #1f2937 !important;
        border-radius: 10px !important;
        padding: 0.25rem;
    }

    /* Primary & secondary buttons */
    div.stButton > button[kind="primary"] {
        background-color: #3b82f6;
        border-color: #3b82f6;
        color: #ffffff;
        font-weight: 600;
        border-radius: 7px;
        height: 42px;
    }
    div.stButton > button[kind="primary"]:hover {
        background-color: #2563eb;
        border-color: #2563eb;
        color: #ffffff;
    }
    div.stButton > button[kind="secondary"] {
        background-color: #0d1422;
        border: 1px solid #2b3648;
        color: #e2e8f0;
        font-weight: 500;
        border-radius: 7px;
        height: 42px;
    }
    div.stButton > button[kind="secondary"]:hover {
        border-color: #3b4d6b;
        background-color: #182235;
    }

    /* 4-stat strip */
    .stat-strip {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        background: #111827;
        border: 1px solid #1f2937;
        border-radius: 10px;
        margin: 0.75rem 0;
        overflow: hidden;
    }
    .stat-cell {
        padding: 1rem 0.9rem;
        text-align: center;
        border-right: 1px solid #1f2937;
    }
    .stat-cell:last-child {
        border-right: none;
    }
    .stat-val {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 1.45rem;
        font-weight: 700;
        color: #3b82f6;
        line-height: 1.2;
    }
    .stat-lbl {
        font-size: 0.76rem;
        color: #94a3b8;
        margin-top: 0.25rem;
    }

    /* Right column cards */
    .side-card {
        background: #111827;
        border: 1px solid #1f2937;
        border-radius: 10px;
        padding: 1.1rem 1.15rem;
        margin-bottom: 0.9rem;
    }
    .model-head {
        display: flex;
        align-items: center;
        gap: 0.65rem;
        padding-bottom: 0.85rem;
        border-bottom: 1px solid #1f2937;
        margin-bottom: 0.75rem;
    }
    .model-badge {
        width: 30px;
        height: 30px;
        border-radius: 6px;
        background: #162238;
        border: 1px solid #263b5e;
        color: #60a5fa;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.72rem;
        font-weight: 600;
        display: inline-flex;
        align-items: center;
        justify-content: center;
    }
    .model-name {
        font-size: 0.9rem;
        font-weight: 600;
        color: #f8fafc;
        line-height: 1.2;
    }
    .model-sub {
        font-size: 0.74rem;
        color: #64748b;
    }
    .kv-row {
        display: flex;
        justify-content: space-between;
        font-size: 0.8rem;
        padding: 0.3rem 0;
    }
    .kv-k { color: #64748b; }
    .kv-v {
        font-family: 'IBM Plex Mono', monospace;
        color: #e2e8f0;
        font-weight: 500;
    }

    /* Affinity distribution mini-bars */
    .dist-head {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        margin-bottom: 0.9rem;
    }
    .dist-title {
        font-size: 0.88rem;
        font-weight: 600;
        color: #f8fafc;
    }
    .dist-range {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.72rem;
        color: #64748b;
    }
    .dist-bars {
        display: grid;
        grid-template-columns: repeat(9, minmax(0, 1fr));
        gap: 5px;
        align-items: end;
        height: 74px;
        padding-top: 0.5rem;
    }
    .dist-col {
        display: flex;
        flex-direction: column;
        align-items: center;
        gap: 4px;
        height: 100%;
        justify-content: flex-end;
    }
    .dist-bar {
        width: 100%;
        border-radius: 3px 3px 0 0;
        background: #1e293b;
        min-height: 6px;
    }
    .dist-bar.active {
        background: #3b82f6;
    }
    .dist-tick {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.62rem;
        color: #64748b;
    }

    /* Verdict pill */
    .verdict-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.5rem;
        margin-bottom: 0.75rem;
    }
    .verdict-pill {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.76rem;
        font-weight: 600;
        padding: 0.25rem 0.65rem;
        border-radius: 5px;
    }
    .pill-strong { color: #3b82f6; background: rgba(59, 130, 246, 0.12); border: 1px solid rgba(59, 130, 246, 0.35); }
    .pill-moderate { color: #fbbf24; background: rgba(251, 191, 36, 0.12); border: 1px solid rgba(251, 191, 36, 0.35); }
    .pill-weak { color: #fb7185; background: rgba(251, 113, 133, 0.12); border: 1px solid rgba(251, 113, 133, 0.35); }

    [data-testid="stMetricValue"] {
        font-family: 'IBM Plex Mono', monospace;
        font-variant-numeric: tabular-nums;
        font-size: 1.3rem !important;
        color: #f8fafc;
    }

    /* Tabs matching dark slate + cyan accent */
    .stTabs [data-baseweb="tab-list"] {
        gap: 1.25rem;
        border-bottom: 1px solid #1f2937;
        margin-bottom: 1rem;
    }
    .stTabs [data-baseweb="tab"] {
        color: #94a3b8;
        font-size: 0.88rem;
        font-weight: 500;
        padding: 0.5rem 0.15rem;
    }
    .stTabs [aria-selected="true"] {
        color: #3b82f6 !important;
    }
    .stTabs [data-baseweb="tab-highlight"] {
        background-color: #3b82f6 !important;
    }

    /* Input blocks */
    .input-block-head {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        margin-bottom: 0.45rem;
    }
    .input-block-title {
        font-size: 0.92rem;
        font-weight: 600;
        color: #f8fafc;
    }
    .input-block-tag {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.7rem;
        color: #64748b;
    }
    div[data-testid="stTextArea"] textarea {
        background-color: #0a0f1a !important;
        border: 1px solid #2b3648 !important;
        border-radius: 7px !important;
        color: #f8fafc !important;
        font-family: 'IBM Plex Mono', ui-monospace, monospace !important;
        font-size: 0.82rem !important;
    }
    div[data-testid="stTextArea"] textarea:focus {
        border-color: #3b82f6 !important;
        box-shadow: 0 0 0 1px #3b82f6 !important;
    }
    div[data-testid="stTextArea"] textarea::placeholder {
        color: #64748b !important;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading model")
def load_resources() -> tuple[Optional[XGBRegressor], list[Any], ESM2Featurizer, dict[str, Any]]:
    model: Optional[XGBRegressor] = None
    train_fps: list[Any] = []
    metrics: dict[str, Any] = {}

    if MODEL_PATH.exists():
        model = XGBRegressor()
        model.load_model(str(MODEL_PATH))

    if TRAIN_FPS_PATH.exists():
        with open(TRAIN_FPS_PATH, "rb") as f:
            train_fps = pickle.load(f)

    if METRICS_PATH.exists():
        try:
            with open(METRICS_PATH, "r", encoding="utf-8") as f:
                metrics = json.load(f)
        except Exception:
            metrics = {}

    return model, train_fps, ESM2Featurizer(), metrics


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_uniprot_fasta(uniprot_id: str) -> tuple[bool, str, str]:
    uid = uniprot_id.strip().upper()
    if not uid:
        return False, "", "Empty UniProt ID"
    try:
        resp = requests.get(f"https://rest.uniprot.org/uniprotkb/{uid}.fasta", timeout=15)
        if resp.status_code != 200:
            return False, "", f"Protein '{uid}' not found in UniProtKB"
        return validate_protein_sequence(resp.text)
    except Exception as exc:
        return False, "", str(exc)


def pkd_to_kd_nm(pkd: float) -> float:
    return float(10.0 ** (9.0 - pkd))


def get_verdict(kd_nm: float) -> tuple[str, str, str]:
    if kd_nm < 100.0:
        return "Strong", "strong", "< 100 nM"
    if kd_nm <= 1000.0:
        return "Moderate", "moderate", "100–1,000 nM"
    return "Weak", "weak", "> 1,000 nM"


def render_stat_strip(n_prots: int, n_ligs: int, metrics: dict[str, Any]) -> None:
    ci = metrics.get("concordance_index")
    rmse = metrics.get("rmse")
    ci_str = f"{ci:.3f}" if isinstance(ci, (int, float)) else "—"
    rmse_str = f"{rmse:.3f}" if isinstance(rmse, (int, float)) else "—"

    st.markdown(
        f"""
        <div class="stat-strip">
            <div class="stat-cell">
                <div class="stat-val">{n_prots:,}</div>
                <div class="stat-lbl">Reviewed targets</div>
            </div>
            <div class="stat-cell">
                <div class="stat-val">{n_ligs:,}</div>
                <div class="stat-lbl">Small-molecule drugs</div>
            </div>
            <div class="stat-cell">
                <div class="stat-val">{ci_str}</div>
                <div class="stat-lbl">Concordance index</div>
            </div>
            <div class="stat-cell">
                <div class="stat-val">{rmse_str}</div>
                <div class="stat-lbl">Test RMSE (pKd)</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_side_column(metrics: dict[str, Any], recent: list[dict[str, Any]]) -> None:
    train_size = metrics.get("train_size", 0)
    pearson_r = metrics.get("pearson_r")
    train_str = f"{train_size:,}" if isinstance(train_size, int) and train_size > 0 else "—"
    r_str = f"{pearson_r:.3f}" if isinstance(pearson_r, (int, float)) else "—"

    st.markdown(
        f"""
        <div class="side-card">
            <div class="model-head">
                <div class="model-badge">XGB</div>
                <div>
                    <div class="model-name">XGBoost + ESM-2</div>
                    <div class="model-sub">Active model</div>
                </div>
            </div>
            <div class="kv-row"><span class="kv-k">Architecture</span><span class="kv-v">XGBRegressor</span></div>
            <div class="kv-row"><span class="kv-k">Protein encoder</span><span class="kv-v">ESM-2 (320-D)</span></div>
            <div class="kv-row"><span class="kv-k">Ligand features</span><span class="kv-v">Morgan 2048</span></div>
            <div class="kv-row"><span class="kv-k">Training pairs</span><span class="kv-v">{train_str}</span></div>
            <div class="kv-row"><span class="kv-k">Pearson r</span><span class="kv-v">{r_str}</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # pKd distribution across recent predictions (bins 1-2 .. 9-10)
    bins = [0] * 9
    latest_bin = -1
    for idx, item in enumerate(recent):
        b = min(max(int(item["pKd"]) - 1, 0), 8)
        bins[b] += 1
        if idx == 0:
            latest_bin = b
    max_b = max(bins) if any(bins) else 1

    bars_html = ""
    labels = ["1-2", "2-3", "3-4", "4-5", "5-6", "6-7", "7-8", "8-9", "9+"]
    for i, count in enumerate(bins):
        height_pct = int((count / max_b) * 100) if count > 0 else 12
        active_cls = " active" if i == latest_bin else ""
        bars_html += (
            f'<div class="dist-col">'
            f'<div class="dist-bar{active_cls}" style="height:{height_pct}%"></div>'
            f'<span class="dist-tick">{labels[i]}</span>'
            f"</div>"
        )

    st.markdown(
        f"""
        <div class="side-card">
            <div class="dist-head">
                <span class="dist-title">Affinity Distribution</span>
                <span class="dist-range">pKd range</span>
            </div>
            <div class="dist-bars">{bars_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_reference_cards(metrics: dict[str, Any]) -> None:
    ci = metrics.get("concordance_index")
    rmse = metrics.get("rmse")
    ci_str = f"{ci:.3f}" if isinstance(ci, (int, float)) else "—"
    rmse_str = f"{rmse:.3f}" if isinstance(rmse, (int, float)) else "—"

    st.markdown(
        f"""
        <div class="side-card">
            <div class="model-name" style="margin-bottom:0.35rem;">Binding Affinity (pKd &amp; Kd)</div>
            <div class="model-sub" style="margin-bottom:0.7rem;line-height:1.45;color:#94a3b8;">
                Measures how tightly a drug attaches to a target protein. <b>Kd</b> is the concentration needed to bind half the target—lower Kd means a smaller dose works. <b>pKd</b> flips this to a log scale where <b>higher = stronger</b>.
            </div>
            <div class="kv-row"><span class="kv-k">Strong (Ideal)</span><span class="kv-v" style="color:#3b82f6;">pKd 7.0–11.0 (&lt; 100 nM)</span></div>
            <div class="kv-row"><span class="kv-k">Moderate</span><span class="kv-v" style="color:#fbbf24;">pKd 6.0–7.0 (100–1k nM)</span></div>
            <div class="kv-row"><span class="kv-k">Weak (Poor)</span><span class="kv-v" style="color:#fb7185;">pKd &lt; 6.0 (&gt; 1,000 nM)</span></div>
        </div>
        <div class="side-card">
            <div class="model-name" style="margin-bottom:0.35rem;">Applicability Domain</div>
            <div class="model-sub" style="margin-bottom:0.7rem;line-height:1.45;color:#94a3b8;">
                Shows how similar this drug is to molecules the model studied during training (Tanimoto score from 0.00 = unseen chemistry to 1.00 = exact match).
            </div>
            <div class="kv-row"><span class="kv-k">In-Domain (Reliable)</span><span class="kv-v" style="color:#3b82f6;">0.30 – 1.00</span></div>
            <div class="kv-row"><span class="kv-k">Out-of-Domain (Caution)</span><span class="kv-v" style="color:#fb7185;">0.00 – 0.29</span></div>
        </div>
        <div class="side-card">
            <div class="model-name" style="margin-bottom:0.35rem;">Concordance Index ({ci_str})</div>
            <div class="model-sub" style="margin-bottom:0.7rem;line-height:1.45;color:#94a3b8;">
                Measures ranking accuracy—how often the model correctly ranks a stronger-binding drug above a weaker one across unseen test pairs.
            </div>
            <div class="kv-row"><span class="kv-k">Ideal / Strong</span><span class="kv-v" style="color:#3b82f6;">0.75 – 1.00 (1.00 perfect)</span></div>
            <div class="kv-row"><span class="kv-k">Good (Current)</span><span class="kv-v" style="color:#fbbf24;">0.70 – 0.74 ({ci_str})</span></div>
            <div class="kv-row"><span class="kv-k">Poor / Random</span><span class="kv-v" style="color:#fb7185;">0.50 (coin flip)</span></div>
        </div>
        <div class="side-card">
            <div class="model-name" style="margin-bottom:0.35rem;">Test RMSE ({rmse_str} pKd)</div>
            <div class="model-sub" style="margin-bottom:0.7rem;line-height:1.45;color:#94a3b8;">
                Root Mean Square Error—the average prediction error in pKd units on unseen pairs. Lower is better; 0.756 means predictions are typically within ~0.76 pKd units.
            </div>
            <div class="kv-row"><span class="kv-k">Ideal / Tight</span><span class="kv-v" style="color:#3b82f6;">0.00 – 0.60 (0.00 perfect)</span></div>
            <div class="kv-row"><span class="kv-k">Good (Current)</span><span class="kv-v" style="color:#fbbf24;">0.61 – 0.85 ({rmse_str})</span></div>
            <div class="kv-row"><span class="kv-k">Poor / Noisy</span><span class="kv-v" style="color:#fb7185;">&gt; 1.00 (&gt; 10&times; Kd error)</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_more_info(metrics: dict[str, Any]) -> None:
    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        st.markdown(
            """
            <div class="side-card" style="height:100%;">
                <div class="model-name" style="margin-bottom:0.5rem;color:#3b82f6;">1. Ligand Analytics</div>
                <div class="kv-row"><span class="kv-k">Standardization</span><span class="kv-v">MolStandardize</span></div>
                <div class="kv-row"><span class="kv-k">Descriptors</span><span class="kv-v">Ro5, QED, TPSA</span></div>
                <div class="kv-row"><span class="kv-k">Alerts</span><span class="kv-v">PAINS filter</span></div>
                <div class="kv-row"><span class="kv-k">Fingerprint</span><span class="kv-v">Morgan 2048-bit</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="side-card" style="height:100%;">
                <div class="model-name" style="margin-bottom:0.5rem;color:#3b82f6;">2. Target Analytics</div>
                <div class="kv-row"><span class="kv-k">Sequence</span><span class="kv-v">UniProtKB FASTA</span></div>
                <div class="kv-row"><span class="kv-k">Embeddings</span><span class="kv-v">ESM-2 (320-D)</span></div>
                <div class="kv-row"><span class="kv-k">3D Structure</span><span class="kv-v">AlphaFold DB</span></div>
                <div class="kv-row"><span class="kv-k">Fallback PDB</span><span class="kv-v">RCSB PDB</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            """
            <div class="side-card" style="height:100%;">
                <div class="model-name" style="margin-bottom:0.5rem;color:#3b82f6;">3. Interaction & Screening</div>
                <div class="kv-row"><span class="kv-k">Predictor</span><span class="kv-v">XGBRegressor</span></div>
                <div class="kv-row"><span class="kv-k">Output</span><span class="kv-v">pKd &amp; Kd (nM)</span></div>
                <div class="kv-row"><span class="kv-k">Domain check</span><span class="kv-v">Max Tanimoto</span></div>
                <div class="kv-row"><span class="kv-k">Batch mode</span><span class="kv-v">CSV screening</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    r1, r2 = st.columns(2, gap="medium")
    with r1:
        st.markdown(
            """
            <div class="side-card">
                <div class="model-name" style="margin-bottom:0.5rem;">Binding Strength Thresholds</div>
                <div class="kv-row"><span class="kv-k">Strong binding</span><span class="kv-v" style="color:#3b82f6;">Kd &lt; 100 nM (pKd &gt; 7.0)</span></div>
                <div class="kv-row"><span class="kv-k">Moderate binding</span><span class="kv-v" style="color:#fbbf24;">100–1,000 nM (6.0–7.0)</span></div>
                <div class="kv-row"><span class="kv-k">Weak binding</span><span class="kv-v" style="color:#fb7185;">Kd &gt; 1,000 nM (pKd &lt; 6.0)</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with r2:
        mse = metrics.get("mse")
        rmse = metrics.get("rmse")
        r_val = metrics.get("pearson_r")
        ci = metrics.get("concordance_index")
        st.markdown(
            f"""
            <div class="side-card">
                <div class="model-name" style="margin-bottom:0.5rem;">Validation Benchmarks</div>
                <div class="kv-row"><span class="kv-k">Test RMSE / MSE</span><span class="kv-v">{f"{rmse:.4f}" if isinstance(rmse, (int, float)) else "—"} / {f"{mse:.4f}" if isinstance(mse, (int, float)) else "—"}</span></div>
                <div class="kv-row"><span class="kv-k">Pearson r</span><span class="kv-v">{f"{r_val:.4f}" if isinstance(r_val, (int, float)) else "—"}</span></div>
                <div class="kv-row"><span class="kv-k">Concordance index</span><span class="kv-v">{f"{ci:.4f}" if isinstance(ci, (int, float)) else "—"}</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_batch_screening(model: Optional[XGBRegressor], featurizer: ESM2Featurizer) -> None:
    with st.container(border=True):
        uploaded = st.file_uploader("Upload CSV (drug_name, smiles)", type=["csv"])
        uid = st.text_input("Target UniProt ID", value="P00519")
        if uploaded and st.button("Run screening", type="primary", use_container_width=True):
            if model is None:
                st.error("Trained model not found. Run `python train_eval.py` first")
                return
            df = pd.read_csv(uploaded)
            if not {"drug_name", "smiles"}.issubset(df.columns):
                st.error("CSV must contain `drug_name` and `smiles` columns")
                return
            ok, seq, msg = fetch_uniprot_fasta(uid)
            if not ok:
                st.error(msg)
                return
            with st.spinner("Screening ligands"):
                emb = featurizer.embed_sequence(seq)
                rows = []
                for _, r in df.iterrows():
                    _, m = sanitize_ligand(str(r["smiles"]))
                    if m is None:
                        continue
                    X = np.concatenate([compute_morgan_fp(m), emb], axis=0).astype(np.float32).reshape(1, -1)
                    pkd = float(model.predict(X)[0])
                    kd = pkd_to_kd_nm(pkd)
                    verdict, _, _ = get_verdict(kd)
                    rows.append(
                        {
                            "Drug": r["drug_name"],
                            "pKd": round(pkd, 2),
                            "Kd (nM)": round(kd, 1),
                            "Binding": verdict,
                        }
                    )
            if not rows:
                st.warning("No valid SMILES found in the uploaded file")
                return
            out = pd.DataFrame(rows).sort_values("pKd", ascending=False).reset_index(drop=True)
            st.table(out.head(30))
            st.download_button(
                "Download CSV",
                out.to_csv(index=False).encode("utf-8"),
                "screening_results.csv",
                "text/csv",
                use_container_width=True,
            )


def main() -> None:
    model, train_fps, featurizer, metrics = load_resources()
    ligands_db, proteins_db = get_catalog()

    if "recent_predictions" not in st.session_state:
        st.session_state.recent_predictions = []

    # --- TOP NAV ---
    nav_left, nav_right = st.columns([3, 1.2])
    with nav_left:
        st.markdown(
            '<div class="nav-brand"><div class="nav-logo">M</div><span class="nav-name">MolMate</span></div>',
            unsafe_allow_html=True,
        )
    with nav_right:
        mode_choice = st.segmented_control(
            "Mode",
            options=["Single", "Batch"],
            default="Single",
            label_visibility="collapsed",
        )

    # --- HERO ---
    st.markdown(
        '<div class="hero-kicker">BIOINFORMATICS <span>· Binding prediction</span></div>'
        '<h1 class="hero-title">MolMate</h1>'
        '<p class="hero-sub">Predict binding affinity (pKd) of any drug compound against reviewed human protein targets.</p>',
        unsafe_allow_html=True,
    )

    tab_predict, tab_info = st.tabs(["Predict", "More Info"])

    with tab_info:
        render_more_info(metrics)

    with tab_predict:
        if mode_choice == "Batch":
            render_batch_screening(model, featurizer)
            return

        # --- FILTER CATALOG ---
        lig_pool = ligands_db
        prot_pool = proteins_db

        lig_map = {item["name"]: item for item in lig_pool}
        prot_map = {f"{item['name']} ({item['uniprot']})": item for item in prot_pool}
        lig_names = list(lig_map.keys())
        prot_names = list(prot_map.keys())

        if "lig_idx" not in st.session_state or (
            st.session_state.lig_idx is not None and st.session_state.lig_idx >= len(lig_names)
        ):
            st.session_state.lig_idx = None
        if "prot_idx" not in st.session_state or (
            st.session_state.prot_idx is not None and st.session_state.prot_idx >= len(prot_names)
        ):
            st.session_state.prot_idx = None
        if "run_now" not in st.session_state:
            st.session_state.run_now = False

        # --- WORKSPACE ---
        main_col, side_col = st.columns([2.35, 1.05], gap="medium")

        with main_col:
            c1, c2 = st.columns(2, gap="medium")
            with c1:
                with st.container(border=True):
                    st.markdown(
                        '<div class="input-block-head">'
                        '<span class="input-block-title">Drug</span>'
                        '<span class="input-block-tag">SMILES</span>'
                        '</div>',
                        unsafe_allow_html=True,
                    )
                    chosen_lig = st.selectbox(
                        "Drug",
                        lig_names,
                        index=st.session_state.lig_idx,
                        placeholder="Select a sample drug (optional)",
                        label_visibility="collapsed",
                    )
                    st.session_state.lig_idx = lig_names.index(chosen_lig) if chosen_lig is not None else None
                    custom_smiles = st.text_area(
                        "Custom drug SMILES",
                        placeholder="Type or paste the drug here",
                        height=84,
                        key="custom_smiles_input",
                        label_visibility="collapsed",
                    )
                    use_custom_smiles = bool(custom_smiles.strip())
                    raw_smiles = custom_smiles.strip() if use_custom_smiles else (
                        lig_map[chosen_lig]["smiles"] if chosen_lig else ""
                    )

            with c2:
                with st.container(border=True):
                    st.markdown(
                        '<div class="input-block-head">'
                        '<span class="input-block-title">Protein</span>'
                        '<span class="input-block-tag">FASTA / Sequence</span>'
                        '</div>',
                        unsafe_allow_html=True,
                    )
                    chosen_prot = st.selectbox(
                        "Target protein",
                        prot_names,
                        index=st.session_state.prot_idx,
                        placeholder="Select a sample protein (optional)",
                        label_visibility="collapsed",
                    )
                    st.session_state.prot_idx = prot_names.index(chosen_prot) if chosen_prot is not None else None
                    uniprot_id = prot_map[chosen_prot]["uniprot"] if chosen_prot else ""
                    custom_prot = st.text_area(
                        "Custom protein sequence",
                        placeholder="Type or paste the protein here",
                        height=84,
                        key="custom_prot_input",
                        label_visibility="collapsed",
                    )
                    custom_prot_clean = custom_prot.strip()
                    is_uniprot_input = bool(
                        re.fullmatch(r"[A-Za-z][A-Za-z0-9]{5,9}", custom_prot_clean)
                        and any(ch.isdigit() for ch in custom_prot_clean)
                    )
                    if is_uniprot_input:
                        uniprot_id = custom_prot_clean.upper()
                    use_fasta = bool(custom_prot_clean) and not is_uniprot_input
                    raw_seq = custom_prot if use_fasta else ""

            btn_predict, btn_random = st.columns([2.2, 1])
            with btn_predict:
                clicked_predict = st.button("Predict binding", type="primary", use_container_width=True)
            with btn_random:
                if st.button("Random", use_container_width=True):
                    rl, rp = sample_random_pair(ligands_db, proteins_db, True)
                    if rl["name"] in lig_map:
                        st.session_state.lig_idx = lig_names.index(rl["name"])
                    pl = f"{rp['name']} ({rp['uniprot']})"
                    if pl in prot_map:
                        st.session_state.prot_idx = prot_names.index(pl)
                    st.session_state["custom_smiles_input"] = ""
                    st.session_state["custom_prot_input"] = ""
                    st.session_state.run_now = True
                    st.rerun()

            should_run = clicked_predict or st.session_state.run_now
            st.session_state.run_now = False

            if should_run:
                if model is None:
                    st.error("Model not found. Run `python train_eval.py` first")
                elif not raw_smiles:
                    st.error("Select a sample drug or type/paste a SMILES string")
                elif not use_fasta and not uniprot_id:
                    st.error("Select a sample protein or type/paste a protein sequence")
                else:
                    canon_smiles, mol = sanitize_ligand(raw_smiles)
                    if mol is None or canon_smiles is None:
                        st.error("Invalid drug SMILES")
                    else:
                        with st.spinner("Predicting binding"):
                            if use_fasta:
                                ok, clean_seq, msg = validate_protein_sequence(raw_seq)
                            else:
                                ok, clean_seq, msg = fetch_uniprot_fasta(uniprot_id)

                            if not ok:
                                st.error(msg)
                            else:
                                fp = compute_morgan_fp(mol)
                                emb = featurizer.embed_sequence(clean_seq)
                                X = np.concatenate([fp, emb], axis=0).astype(np.float32).reshape(1, -1)
                                pkd = float(model.predict(X)[0])
                                kd_nm = pkd_to_kd_nm(pkd)
                                verdict, status, threshold_note = get_verdict(kd_nm)
                                max_tan, domain = compute_max_tanimoto(mol, train_fps)
                                medchem = compute_medchem_profile(mol)

                                lig_display = "Custom SMILES" if use_custom_smiles else chosen_lig
                                prot_display = "Custom FASTA" if use_fasta else (uniprot_id if is_uniprot_input else chosen_prot)
                                kd_str = f"{kd_nm:,.1f} nM" if kd_nm < 100 else f"{kd_nm:,.0f} nM"

                                st.session_state.recent_predictions.insert(
                                    0,
                                    {
                                        "Drug": lig_display,
                                        "Target protein": prot_display,
                                        "pKd": round(pkd, 2),
                                        "Kd (nM)": kd_str,
                                        "Binding": verdict,
                                    },
                                )
                                st.session_state.recent_predictions = st.session_state.recent_predictions[:8]

                                with st.container(border=True):
                                    st.markdown(
                                        f"""
                                        <div class="verdict-row">
                                            <span style="font-weight:600;color:#f8fafc;">{lig_display} &times; {prot_display}</span>
                                            <span class="verdict-pill pill-{status}">{verdict} binding ({threshold_note})</span>
                                        </div>
                                        """,
                                        unsafe_allow_html=True,
                                    )
                                    m1, m2, m3 = st.columns(3)
                                    m1.metric("Predicted pKd", f"{pkd:.2f}")
                                    m2.metric("Kd", kd_str)
                                    m3.metric("Applicability domain", domain, f"Tanimoto {max_tan:.2f}")

                                    st.divider()

                                    v1, v2 = st.columns([1, 1.35])
                                    with v1:
                                        st.caption("2D ligand structure")
                                        st.image(Draw.MolToImage(mol, size=(340, 270)), use_container_width=True)
                                    with v2:
                                        st.caption("3D target structure (AlphaFold DB)")
                                        pdb_text = fetch_alphafold_pdb(uniprot_id) if not use_fasta else None
                                        if pdb_text:
                                            showmol(build_protein_view(pdb_text, width=440, height=275), height=280, width=440)
                                        else:
                                            st.info("3D structure unavailable for custom FASTA input")

                                    with st.expander("Technical details & MedChem"):
                                        summary_df = pd.DataFrame(
                                            [
                                                {
                                                    "MW": round(medchem["mw"], 1),
                                                    "cLogP": round(medchem["clogp"], 2),
                                                    "HBD / HBA": f"{medchem['hbd']} / {medchem['hba']}",
                                                    "TPSA": round(medchem["tpsa"], 1),
                                                    "Ro5 violations": medchem["lipinski_violations"],
                                                    "QED": round(medchem["qed"], 3),
                                                    "PAINS": "Alert" if medchem["pains_alert"] else "Clear",
                                                    "Max Tanimoto": round(max_tan, 2),
                                                    "Domain": domain,
                                                }
                                            ]
                                        )
                                        st.table(summary_df)
                                        st.caption("Canonical SMILES")
                                        st.code(canon_smiles, language=None)

            # --- RECENT PREDICTIONS ---
            with st.container(border=True):
                st.markdown("**Recent Predictions**")
                if st.session_state.recent_predictions:
                    st.table(pd.DataFrame(st.session_state.recent_predictions))
                else:
                    st.caption("Run a prediction or click Random to populate recent results")

        with side_col:
            render_reference_cards(metrics)


if __name__ == "__main__":
    main()
