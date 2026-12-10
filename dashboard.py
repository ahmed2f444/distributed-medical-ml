"""Streamlit GUI for Distributed Medical Image Processing (PyTorch DDP + Gloo)."""

from __future__ import annotations

import base64
import html
import json
import os
from pathlib import Path
import threading

import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from src.cluster_inference import (
    DEFAULT_NODES,
    NodeConfig,
    NodeStatus,
    SYSTEM_TEST_IMAGES_DIR,
    TEST_EXPORTS_DIR,
    classify_scan_on_both_nodes,
    get_local_ssh_public_key,
    list_running_virtualbox_vms,
    load_system_testing_manifest,
    load_test_exports_history,
    probe_cluster_nodes,
    start_cluster_vms,
    sync_cluster_inference_assets,
    wait_for_partner_node,
)
from src.preprocessing import (
    discover_mri_pairs,
    preprocess_scan_and_mask,
    preprocess_single_scan,
)

PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results"
OVERLAYS_DIR = RESULTS_DIR / "overlays"
DATA_DIR = PROJECT_ROOT / "data" / "lgg-mri-segmentation"
TEST_EXPORTS_DIR.mkdir(parents=True, exist_ok=True)


st.set_page_config(
    page_title="Distributed Medical ML Cluster",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&family=Space+Grotesk:wght@500;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

    :root {
        --vol-bg: #070A14;
        --vol-aura: #151C36;
        --vol-glass: rgba(15, 23, 42, 0.58);
        --vol-glass-strong: rgba(15, 23, 42, 0.82);
        --vol-border: rgba(148, 163, 184, 0.18);
        --vol-sky: #38BDF8;
        --vol-violet: #A78BFA;
        --vol-indigo: #818CF8;
        --vol-emerald: #34D399;
        --vol-rose: #FB7185;
        --vol-amber: #FBBF24;
        --vol-text: #F1F5F9;
        --vol-muted: #94A3B8;
    }

    @keyframes volSlideUp {
        from { opacity: 0; transform: translateY(10px); }
        to   { opacity: 1; transform: translateY(0); }
    }
    @keyframes ringSweep {
        from { stroke-dashoffset: 251; }
    }
    @keyframes pulseBeacon {
        0%, 100% { transform: scale(1); opacity: 1; }
        50%      { transform: scale(1.45); opacity: 0.45; }
    }
    @keyframes linkFlow {
        to { stroke-dashoffset: -36; }
    }

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    code, pre, .mono {
        font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, monospace !important;
    }

    .stApp {
        background:
            radial-gradient(ellipse 80% 45% at 50% -5%, rgba(99, 102, 241, 0.18) 0%, transparent 65%),
            radial-gradient(circle at 15% 20%, rgba(56, 189, 248, 0.08) 0%, transparent 40%),
            radial-gradient(circle at 85% 30%, rgba(167, 139, 250, 0.07) 0%, transparent 42%),
            var(--vol-bg);
        color: var(--vol-text);
    }

    .block-container {
        padding-top: 0.85rem;
        padding-bottom: 2.5rem;
        max-width: 1420px;
    }

    /* Remove Streamlit's mismatched top white/gray bar while keeping sidebar toggle */
    header[data-testid="stHeader"] {
        background: transparent !important;
        border-bottom: none !important;
        height: 2.4rem !important;
    }
    [data-testid="stDecoration"],
    [data-testid="stAppDeployButton"] {
        display: none !important;
    }
    [data-testid="stToolbar"] {
        opacity: 0.55;
        transition: opacity 0.2s ease;
    }
    [data-testid="stToolbar"]:hover {
        opacity: 1;
    }

    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #090D1C 0%, #070A14 100%);
        border-right: 1px solid var(--vol-border);
    }
    section[data-testid="stSidebar"] > div:first-child {
        padding-top: 1.1rem;
    }

    /* Volumetric Top Header */
    .vol-hero {
        background: linear-gradient(135deg, rgba(21, 28, 54, 0.85) 0%, rgba(12, 18, 36, 0.92) 100%);
        backdrop-filter: blur(14px);
        border: 1px solid rgba(129, 140, 248, 0.25);
        border-radius: 16px;
        padding: 1.15rem 1.45rem;
        margin-bottom: 1rem;
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 0.85rem;
        box-shadow: 0 14px 38px rgba(0, 0, 0, 0.35), inset 0 1px 0 rgba(255, 255, 255, 0.06);
        animation: volSlideUp 0.45s cubic-bezier(0.22, 1, 0.36, 1) both;
    }
    .vol-eyebrow {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.11em;
        color: var(--vol-indigo);
        margin-bottom: 0.25rem;
    }
    .vol-title {
        font-family: 'Space Grotesk', 'Plus Jakarta Sans', sans-serif;
        font-size: 1.55rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: #FFFFFF;
        margin: 0;
        line-height: 1.2;
    }
    .vol-sub {
        font-size: 0.86rem;
        color: var(--vol-muted);
        margin-top: 0.28rem;
    }
    .vol-pills {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
    }
    .vol-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        padding: 0.34rem 0.76rem;
        border-radius: 999px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.73rem;
        font-weight: 600;
        border: 1px solid rgba(56, 189, 248, 0.32);
        background: rgba(56, 189, 248, 0.10);
        color: #BAE6FD;
    }
    .vol-pill.violet {
        border-color: rgba(167, 139, 250, 0.35);
        background: rgba(167, 139, 250, 0.12);
        color: #DDD6FE;
    }

    /* Radial KPI Glass Cards */
    .gauge-card {
        background: var(--vol-glass);
        backdrop-filter: blur(12px);
        border: 1px solid var(--vol-border);
        border-radius: 14px;
        padding: 0.8rem 0.95rem;
        display: flex;
        align-items: center;
        gap: 0.85rem;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.22);
        animation: volSlideUp 0.5s cubic-bezier(0.22, 1, 0.36, 1) both;
    }
    .gauge-ring {
        width: 58px;
        height: 58px;
        transform: rotate(-90deg);
        flex-shrink: 0;
    }
    .gauge-fill {
        animation: ringSweep 1.25s cubic-bezier(0.22, 1, 0.36, 1) both;
    }
    .gauge-label {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.68rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: var(--vol-muted);
    }
    .gauge-val {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.12rem;
        font-weight: 700;
        color: #FFFFFF;
        font-variant-numeric: tabular-nums;
        white-space: nowrap;
        line-height: 1.2;
        margin-top: 0.12rem;
    }
    .gauge-note {
        font-size: 0.72rem;
        color: var(--vol-sky);
        margin-top: 0.1rem;
    }

    /* Native Metric fallback for Archive sub-metrics */
    div[data-testid="stMetric"] {
        background: var(--vol-glass);
        backdrop-filter: blur(10px);
        border: 1px solid var(--vol-border);
        border-radius: 12px;
        padding: 0.75rem 0.9rem;
    }
    div[data-testid="stMetricValue"] {
        font-family: 'JetBrains Mono', monospace !important;
        font-variant-numeric: tabular-nums;
    }

    /* Section Header */
    .sec-eyebrow {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.7rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        color: var(--vol-sky);
        margin-bottom: 0.15rem;
    }
    .sec-title {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.22rem;
        font-weight: 700;
        color: #FFFFFF;
        margin: 0 0 0.2rem 0;
    }
    .sec-desc {
        font-size: 0.86rem;
        color: var(--vol-muted);
        margin-bottom: 0.85rem;
    }

    /* Glass Node HUD Cards */
    .vol-node-card {
        background: var(--vol-glass);
        backdrop-filter: blur(12px);
        border: 1px solid var(--vol-border);
        border-radius: 14px;
        padding: 1rem 1.15rem;
        min-height: 158px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        margin-bottom: 0.65rem;
        box-shadow: 0 10px 28px rgba(0, 0, 0, 0.26);
        animation: volSlideUp 0.5s cubic-bezier(0.22, 1, 0.36, 1) both;
    }
    .vol-node-card.ready { border-color: rgba(52, 211, 153, 0.38); }
    .vol-node-card.warn  { border-color: rgba(251, 191, 36, 0.38); }
    .vol-node-card.off   { border-color: rgba(251, 113, 133, 0.32); }

    .node-head {
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        gap: 0.5rem;
        margin-bottom: 0.6rem;
    }
    .node-name {
        font-size: 0.98rem;
        font-weight: 700;
        color: #FFFFFF;
    }
    .node-sub {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.73rem;
        color: var(--vol-muted);
        margin-top: 0.2rem;
    }

    .led-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.38rem;
        padding: 0.22rem 0.62rem;
        border-radius: 999px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.7rem;
        font-weight: 700;
        text-transform: uppercase;
        white-space: nowrap;
    }
    .led-badge.ready { background: rgba(52, 211, 153, 0.14); color: #6EE7B7; border: 1px solid rgba(52, 211, 153, 0.38); }
    .led-badge.warn  { background: rgba(251, 191, 36, 0.14); color: #FDE68A; border: 1px solid rgba(251, 191, 36, 0.38); }
    .led-badge.off   { background: rgba(251, 113, 133, 0.14); color: #FECDD3; border: 1px solid rgba(251, 113, 133, 0.35); }

    .led-dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        display: inline-block;
    }
    .led-dot.ready { background: #34D399; box-shadow: 0 0 8px #34D399; animation: pulseBeacon 1.8s infinite; }
    .led-dot.warn  { background: #FBBF24; }
    .led-dot.off   { background: #FB7185; }

    .cap-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.4rem;
    }
    .cap-tag {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.71rem;
        padding: 0.2rem 0.52rem;
        border-radius: 7px;
        border: 1px solid var(--vol-border);
        background: rgba(7, 10, 20, 0.6);
    }
    .cap-tag.ok  { border-color: rgba(56, 189, 248, 0.32); color: #BAE6FD; background: rgba(56, 189, 248, 0.08); }
    .cap-tag.bad { border-color: rgba(251, 113, 133, 0.28); color: #FECDD3; background: rgba(251, 113, 133, 0.08); }

    .node-err {
        margin-top: 0.55rem;
        padding: 0.45rem 0.65rem;
        border-radius: 8px;
        background: rgba(251, 113, 133, 0.09);
        border: 1px solid rgba(251, 113, 133, 0.28);
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.73rem;
        color: #FECDD3;
        word-break: break-word;
    }

    /* Animated Link Strip */
    .mesh-strip {
        background: var(--vol-glass);
        border: 1px solid var(--vol-border);
        border-radius: 12px;
        padding: 0.5rem 1rem;
        margin-bottom: 0.75rem;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.8rem;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.74rem;
        color: var(--vol-muted);
    }
    .mesh-line {
        stroke-dasharray: 6 6;
        animation: linkFlow 1.2s linear infinite;
    }

    /* Verdict & Prediction Stats */
    .verdict-glass {
        border-radius: 14px;
        padding: 0.95rem 1.2rem;
        margin-bottom: 0.9rem;
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 0.6rem;
        backdrop-filter: blur(12px);
    }
    .verdict-tumor {
        background: linear-gradient(90deg, rgba(251, 113, 133, 0.16) 0%, rgba(15, 23, 42, 0.85) 100%);
        border: 1px solid rgba(251, 113, 133, 0.42);
    }
    .verdict-clear {
        background: linear-gradient(90deg, rgba(52, 211, 153, 0.16) 0%, rgba(15, 23, 42, 0.85) 100%);
        border: 1px solid rgba(52, 211, 153, 0.42);
    }
    .verdict-warn {
        background: linear-gradient(90deg, rgba(251, 191, 36, 0.16) 0%, rgba(15, 23, 42, 0.85) 100%);
        border: 1px solid rgba(251, 191, 36, 0.42);
    }

    .pred-grid {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 0.45rem;
        margin-top: 0.55rem;
    }
    .pred-cell {
        background: var(--vol-glass);
        border: 1px solid var(--vol-border);
        border-radius: 9px;
        padding: 0.48rem 0.65rem;
    }
    .pred-k {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.66rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: var(--vol-muted);
    }
    .pred-v {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.86rem;
        font-weight: 600;
        color: #FFFFFF;
        margin-top: 0.12rem;
    }

    .sidebar-vm {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 0.42rem 0.65rem;
        border-radius: 9px;
        background: rgba(15, 23, 42, 0.65);
        border: 1px solid var(--vol-border);
        margin-bottom: 0.4rem;
        font-size: 0.78rem;
    }

    /* Interactive Buttons & Expanders */
    .stButton > button {
        border-radius: 10px;
        font-weight: 600;
        border: 1px solid var(--vol-border);
        background: rgba(15, 23, 42, 0.75);
        transition: border-color 0.18s ease, box-shadow 0.18s ease;
    }
    .stButton > button:hover {
        border-color: var(--vol-sky);
        box-shadow: 0 0 14px rgba(56, 189, 248, 0.22);
    }
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #0EA5E9 0%, #6366F1 100%);
        border: 1px solid rgba(56, 189, 248, 0.55);
        color: #FFFFFF;
        box-shadow: 0 6px 20px rgba(99, 102, 241, 0.35);
    }

    div[data-testid="stExpander"] {
        background: var(--vol-glass);
        border: 1px solid var(--vol-border);
        border-radius: 12px;
    }

    /* Transform native st.radio bullet circles into sleek modern pills */
    [data-testid="stRadio"] div[role="radiogroup"] {
        gap: 0.36rem;
    }
    [data-testid="stRadio"] div[role="radiogroup"] > label {
        margin: 0 !important;
        padding: 0.46rem 0.78rem !important;
        border-radius: 10px !important;
        border: 1px solid rgba(148, 163, 184, 0.16) !important;
        background: rgba(15, 23, 42, 0.55) !important;
        cursor: pointer !important;
        transition: border-color 0.18s ease, background 0.18s ease, box-shadow 0.18s ease, transform 0.15s ease !important;
        display: flex !important;
        align-items: center !important;
    }
    section[data-testid="stSidebar"] [data-testid="stRadio"],
    section[data-testid="stSidebar"] [data-testid="stRadio"] > div,
    section[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] {
        align-items: stretch !important;
        width: 100% !important;
    }
    section[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label {
        width: 100% !important;
        box-sizing: border-box !important;
    }
    [data-testid="stRadio"] div[role="radiogroup"][aria-orientation="horizontal"] {
        gap: 0.5rem !important;
        flex-wrap: wrap !important;
    }
    [data-testid="stRadio"] div[role="radiogroup"][aria-orientation="horizontal"] > label {
        border-radius: 999px !important;
        padding: 0.42rem 0.95rem !important;
    }
    [data-testid="stRadio"] div[role="radiogroup"] > label div:not(:has(p)) {
        display: none !important;
    }
    [data-testid="stRadio"] div[role="radiogroup"] > label::before {
        content: "";
        width: 6px;
        height: 6px;
        border-radius: 50%;
        background: rgba(148, 163, 184, 0.35);
        margin-right: 0.55rem;
        flex-shrink: 0;
        transition: background 0.18s ease, box-shadow 0.18s ease, transform 0.18s ease;
    }
    [data-testid="stRadio"] div[role="radiogroup"] > label:hover {
        border-color: rgba(56, 189, 248, 0.48) !important;
        background: rgba(21, 32, 60, 0.8) !important;
        transform: translateX(2px);
    }
    [data-testid="stRadio"] div[role="radiogroup"][aria-orientation="horizontal"] > label:hover {
        transform: translateY(-1px);
    }
    [data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) {
        background: linear-gradient(90deg, rgba(56, 189, 248, 0.20) 0%, rgba(129, 140, 248, 0.22) 100%) !important;
        border-color: rgba(56, 189, 248, 0.72) !important;
        box-shadow: 0 4px 16px rgba(56, 189, 248, 0.16), inset 0 1px 0 rgba(255, 255, 255, 0.08) !important;
    }
    [data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked)::before {
        background: #38BDF8;
        box-shadow: 0 0 8px #38BDF8;
        transform: scale(1.15);
    }
    [data-testid="stRadio"] div[role="radiogroup"] > label p {
        font-size: 0.83rem !important;
        font-weight: 500 !important;
        color: #CBD5E1 !important;
        margin: 0 !important;
    }
    [data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) p {
        color: #FFFFFF !important;
        font-weight: 600 !important;
    }
    hr {
        border-color: var(--vol-border);
        margin: 1.1rem 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


CHART_PALETTE = ["#38BDF8", "#A78BFA", "#34D399", "#FB7185"]


def _style_chart(chart: alt.Chart) -> alt.Chart:
    """Apply volumetric dark-indigo styling to Altair charts."""
    return (
        chart.configure_view(strokeOpacity=0, fill="rgba(15, 23, 42, 0.55)")
        .configure_axis(
            labelColor="#94A3B8",
            titleColor="#CBD5E1",
            gridColor="rgba(148, 163, 184, 0.14)",
            domainColor="rgba(148, 163, 184, 0.22)",
            tickColor="rgba(148, 163, 184, 0.22)",
            labelFontSize=11,
            titleFontSize=12,
        )
        .configure_title(color="#F1F5F9", fontSize=14, anchor="start", offset=10)
        .configure_legend(labelColor="#CBD5E1", titleColor="#94A3B8")
    )


def _render_section_header(eyebrow: str, title: str, desc: str) -> None:
    st.markdown(
        f"""
        <div class="sec-eyebrow">{html.escape(eyebrow)}</div>
        <h2 class="sec-title">{html.escape(title)}</h2>
        <div class="sec-desc">{html.escape(desc)}</div>
        """,
        unsafe_allow_html=True,
    )


def _render_radial_gauge_card(
    col,
    label: str,
    value_text: str,
    note: str,
    fraction: float,
    stroke_color: str,
) -> None:
    clamped = max(0.05, min(1.0, float(fraction)))
    circumference = 251.3
    offset = circumference * (1.0 - clamped)
    with col:
        st.markdown(
            f"""
            <div class="gauge-card">
                <svg viewBox="0 0 96 96" class="gauge-ring">
                    <circle cx="48" cy="48" r="40" fill="none" stroke="rgba(148,163,184,0.16)" stroke-width="8"/>
                    <circle cx="48" cy="48" r="40" fill="none" stroke="{stroke_color}"
                            stroke-width="8" stroke-linecap="round" class="gauge-fill"
                            style="stroke-dasharray:{circumference}; stroke-dashoffset:{offset:.1f};"/>
                </svg>
                <div>
                    <div class="gauge-label">{html.escape(label)}</div>
                    <div class="gauge-val">{html.escape(value_text)}</div>
                    <div class="gauge-note" style="color:{stroke_color};">{html.escape(note)}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _encode_png_b64(img_rgb_or_gray: np.ndarray, size: int = 128) -> str:
    resized = cv2.resize(img_rgb_or_gray, (size, size), interpolation=cv2.INTER_AREA)
    if resized.ndim == 2:
        bgr = cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)
    else:
        bgr = cv2.cvtColor(resized, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _render_3d_slice_stack(
    layers: list[dict[str, str]],
    initial_idx: int,
    stage_title: str,
    height: int = 330,
) -> None:
    """Render an interactive 3D isometric MRI slice stack using CSS 3D perspective."""
    if not layers:
        return
    layers_json = json.dumps(layers)
    safe_title = html.escape(stage_title)
    max_idx = max(0, len(layers) - 1)
    init = max(0, min(max_idx, initial_idx))

    html_doc = f"""
    <!DOCTYPE html>
    <html>
    <head>
      <style>
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{
          background: radial-gradient(circle at 50% 20%, rgba(30, 41, 82, 0.65) 0%, rgba(10, 15, 30, 0.92) 72%);
          color: #E2E8F0;
          font-family: ui-sans-serif, system-ui, -apple-system, sans-serif;
          border: 1px solid rgba(148, 163, 184, 0.22);
          border-radius: 14px;
          padding: 14px 18px;
          overflow: hidden;
        }}
        .top {{
          display: flex;
          justify-content: space-between;
          align-items: center;
          font-size: 12px;
          margin-bottom: 6px;
        }}
        .title {{ font-weight: 700; color: #F8FAFC; }}
        .badge {{
          font-family: ui-monospace, monospace;
          color: #38BDF8;
          background: rgba(56, 189, 248, 0.12);
          border: 1px solid rgba(56, 189, 248, 0.35);
          padding: 2px 9px;
          border-radius: 999px;
          font-size: 11px;
        }}
        .stage {{
          perspective: 960px;
          height: 224px;
          position: relative;
          display: flex;
          align-items: center;
          justify-content: center;
        }}
        .layer {{
          position: absolute;
          width: 152px;
          height: 152px;
          border-radius: 14px;
          overflow: hidden;
          cursor: pointer;
          transition: transform 0.36s cubic-bezier(0.22, 1, 0.36, 1), opacity 0.25s ease, border-color 0.25s ease, box-shadow 0.25s ease;
          background: #070A14;
        }}
        .layer img {{
          width: 100%;
          height: 100%;
          object-fit: cover;
          display: block;
        }}
        .layer-tag {{
          position: absolute;
          bottom: 5px;
          left: 6px;
          right: 6px;
          text-align: center;
          font-family: ui-monospace, monospace;
          font-size: 10px;
          background: rgba(7, 10, 20, 0.78);
          color: #E2E8F0;
          border-radius: 5px;
          padding: 1px 4px;
        }}
        .controls {{
          display: flex;
          align-items: center;
          gap: 10px;
          font-family: ui-monospace, monospace;
          font-size: 11px;
          color: #94A3B8;
          margin-top: 4px;
        }}
        input[type=range] {{
          flex: 1;
          accent-color: #38BDF8;
          cursor: pointer;
        }}
      </style>
    </head>
    <body>
      <div class="top">
        <span class="title">{safe_title}</span>
        <span id="lbl" class="badge"></span>
      </div>
      <div class="stage" id="stage"></div>
      <div class="controls">
        <span>Layer 1</span>
        <input id="scrubber" type="range" min="0" max="{max_idx}" value="{init}" />
        <span>Layer {len(layers)}</span>
      </div>
      <script>
        const LAYERS = {layers_json};
        const stage = document.getElementById("stage");
        const scrubber = document.getElementById("scrubber");
        const lbl = document.getElementById("lbl");

        LAYERS.forEach((item, idx) => {{
          const div = document.createElement("div");
          div.className = "layer";
          div.onclick = () => {{ scrubber.value = idx; render(idx); }};
          const img = document.createElement("img");
          img.src = "data:image/png;base64," + item.b64;
          const tag = document.createElement("div");
          tag.className = "layer-tag";
          tag.textContent = item.short;
          div.appendChild(img);
          div.appendChild(tag);
          stage.appendChild(div);
        }});

        function render(active) {{
          active = Number(active);
          lbl.textContent = LAYERS[active].label;
          const els = stage.querySelectorAll(".layer");
          els.forEach((el, i) => {{
            const diff = i - active;
            const y = diff * 22;
            const z = i === active ? 52 : -Math.abs(diff) * 18;
            const scale = i === active ? 1.10 : 0.90;
            el.style.transform = `translateY(${{y}}px) translateZ(${{z}}px) rotateX(54deg) rotateZ(-22deg) scale(${{scale}})`;
            el.style.zIndex = i === active ? 30 : 15 - Math.abs(diff);
            el.style.opacity = i === active ? 1 : Math.max(0.32, 0.72 - Math.abs(diff) * 0.14);
            el.style.border = i === active ? "2px solid #38BDF8" : "1px solid rgba(148, 163, 184, 0.3)";
            el.style.boxShadow = i === active ? "0 16px 36px rgba(56, 189, 248, 0.38)" : "none";
          }});
        }}

        scrubber.addEventListener("input", (e) => render(e.target.value));
        render({init});
      </script>
    </body>
    </html>
    """
    components.html(html_doc, height=height, scrolling=False)


@st.cache_data(ttl=10)
def get_running_vms() -> list[str] | None:
    return list_running_virtualbox_vms()


@st.cache_resource
def get_solo_autostart_state() -> dict[str, object]:
    """Launch local Solo VMs + quick sync once in a non-blocking background daemon thread."""
    state: dict[str, object] = {"status": "idle", "logs": [], "error": None}
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return state

    state["status"] = "running"

    def _worker() -> None:
        try:
            boot_logs = start_cluster_vms(
                DEFAULT_NODES,
                headless=True,
                ssh_timeout_sec=65,
                boot_retries=2,
            )
            sync_logs = sync_cluster_inference_assets(DEFAULT_NODES)
            state["logs"] = [*boot_logs, *sync_logs]
            state["status"] = "ready"
        except Exception as exc:
            state["error"] = str(exc)
            state["status"] = "error"
        finally:
            try:
                get_running_vms.clear()
                get_cached_node_statuses.clear()
            except Exception:
                pass

    threading.Thread(target=_worker, daemon=True, name="solo-cluster-autostart").start()
    return state


@st.cache_data(ttl=10)
def get_cached_node_statuses(
    node0_host: str,
    node1_host: str,
    node0_user: str,
    node1_user: str,
    node1_local_vm: bool = True,
    node1_proxy_jump: str = "",
) -> list[NodeStatus]:
    nodes = _build_node_configs(
        node0_host,
        node1_host,
        node0_user,
        node1_user,
        node1_local_vm=node1_local_vm,
        node1_proxy_jump=node1_proxy_jump,
    )
    return probe_cluster_nodes(nodes)


def _build_node_configs(
    node0_host: str,
    node1_host: str,
    node0_user: str,
    node1_user: str | None = None,
    node1_local_vm: bool = True,
    node1_proxy_jump: str = "",
) -> tuple[NodeConfig, NodeConfig]:
    u0 = node0_user.strip() or DEFAULT_NODES[0].username
    u1 = (node1_user or "").strip() or u0
    h0 = node0_host.strip() or DEFAULT_NODES[0].host
    h1 = node1_host.strip() or DEFAULT_NODES[1].host
    return (
        NodeConfig(
            node_id=DEFAULT_NODES[0].node_id,
            display_name=DEFAULT_NODES[0].display_name,
            vm_name=DEFAULT_NODES[0].vm_name,
            host=h0,
            username=u0,
            is_local_vm=True,
        ),
        NodeConfig(
            node_id=DEFAULT_NODES[1].node_id,
            display_name=(
                DEFAULT_NODES[1].display_name if node1_local_vm else "Node 1 (Partner Device)"
            ),
            vm_name=DEFAULT_NODES[1].vm_name,
            host=h1,
            username=u1,
            is_local_vm=node1_local_vm,
            proxy_jump=node1_proxy_jump.strip(),
        ),
    )


@st.cache_data
def get_dataset_index() -> list[dict[str, str]]:
    if not DATA_DIR.exists():
        return []
    pairs = discover_mri_pairs(DATA_DIR)
    return [
        {
            "patient_id": p.patient_id,
            "scan_name": p.scan_path.name,
            "scan_path": str(p.scan_path),
            "mask_path": str(p.mask_path),
        }
        for p in pairs
    ]


def load_run_metrics() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load per-epoch run CSVs and summary CSV from results/."""
    run_frames: list[pd.DataFrame] = []
    for csv_path in sorted(RESULTS_DIR.glob("metrics_*.csv")):
        try:
            df = pd.read_csv(csv_path)
            if not df.empty:
                df["run_label"] = csv_path.stem.replace("metrics_", "")
                run_frames.append(df)
        except Exception:
            continue

    combined_runs = pd.concat(run_frames, ignore_index=True) if run_frames else pd.DataFrame()

    summary_path = RESULTS_DIR / "benchmark_summary.csv"
    if summary_path.exists():
        summary_df = pd.read_csv(summary_path)
    elif not combined_runs.empty:
        grouped = (
            combined_runs.groupby(["run_label", "world_size"], as_index=False)
            .agg(
                epochs=("epoch", "count"),
                mean_epoch_time_sec=("epoch_time_sec", "mean"),
                mean_throughput_img_per_sec=("throughput_img_per_sec", "mean"),
                best_val_dice=("val_dice", "max"),
                final_val_loss=("val_loss", "last"),
            )
            .rename(columns={"run_label": "label"})
        )
        t1_rows = grouped.loc[grouped["world_size"] == 1, "mean_epoch_time_sec"]
        if not t1_rows.empty:
            t1 = float(t1_rows.iloc[0])
            grouped["speedup_vs_single"] = t1 / grouped["mean_epoch_time_sec"]
        else:
            grouped["speedup_vs_single"] = np.nan
        summary_df = grouped.sort_values(["world_size", "label"])
    else:
        summary_df = pd.DataFrame()

    return combined_runs, summary_df


def _render_preview_from_bytes(image_bytes: bytes, suffix: str) -> np.ndarray | None:
    tmp_path = TEST_EXPORTS_DIR / f".ui_preview_tmp{suffix or '.png'}"
    try:
        tmp_path.write_bytes(image_bytes)
        _, preview_u8 = preprocess_single_scan(
            tmp_path, image_size=256, in_channels=1, apply_denoise=False
        )
        return preview_u8
    except Exception:
        return None
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _render_node_status_card(col, status: NodeStatus, is_booting: bool = False) -> None:
    if status.ready_for_inference:
        state_cls, badge_text = "ready", "Ready"
    elif status.ssh_reachable:
        state_cls, badge_text = "warn", "Needs Sync"
    elif is_booting and status.vm_running:
        state_cls, badge_text = "warn", "Booting"
    else:
        state_cls, badge_text = "off", "Offline"

    host_kind = (
        "Local VM Running"
        if status.vm_running
        else ("Local VM Stopped" if status.vm_running is False else "Remote / Partner")
    )
    caps = [
        ("SSH", status.ssh_reachable),
        ("PyTorch Env", status.python_ready),
        ("Model", status.checkpoint_ready),
        ("Script", status.classifier_ready),
    ]
    caps_html = "".join(
        f'<span class="cap-tag {"ok" if ok else "bad"}">'
        f'{"✓" if ok else "✕"} {html.escape(name)}</span>'
        for name, ok in caps
    )
    host_display = status.hostname or status.vm_name
    err_msg = (
        "VM is booting — SSH will connect automatically once Ubuntu finishes starting."
        if (is_booting and status.vm_running and not status.ssh_reachable)
        else status.error
    )
    err_html = (
        f'<div class="node-err">{html.escape(err_msg)}</div>' if err_msg else ""
    )

    with col:
        st.markdown(
            f"""
            <div class="vol-node-card {state_cls}">
                <div>
                    <div class="node-head">
                        <div>
                            <div class="node-name">{html.escape(status.display_name)}</div>
                            <div class="node-sub">{html.escape(host_display)} · {html.escape(status.host)} · {html.escape(host_kind)}</div>
                        </div>
                        <span class="led-badge {state_cls}">
                            <span class="led-dot {state_cls}"></span>{badge_text}
                        </span>
                    </div>
                    <div class="cap-row">{caps_html}</div>
                </div>
                {err_html}
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_mesh_link_strip(statuses: list[NodeStatus], is_multi: bool) -> None:
    s0, s1 = statuses[0], statuses[1]
    both_ready = s0.ready_for_inference and s1.ready_for_inference
    line_color = "#34D399" if both_ready else ("#38BDF8" if s0.ssh_reachable else "#64748B")
    transport = "Tailscale ProxyJump Mesh" if is_multi else "Host-Only VirtualBox Gloo"
    state_label = "MESH ARMED · 2/2 READY" if both_ready else "AWAITING FULL CLUSTER SYNC"

    st.markdown(
        f"""
        <div class="mesh-strip">
            <span>{html.escape(s0.hostname or 'node0')} ({html.escape(s0.host)})</span>
            <svg viewBox="0 0 260 18" style="flex:1; max-width:280px; height:18px;">
                <line x1="6" y1="9" x2="254" y2="9" stroke="rgba(148,163,184,0.22)" stroke-width="2" />
                <line x1="6" y1="9" x2="254" y2="9" stroke="{line_color}" stroke-width="2" class="mesh-line" />
                <circle cx="6" cy="9" r="3.5" fill="{line_color}" />
                <circle cx="254" cy="9" r="3.5" fill="{line_color}" />
            </svg>
            <span>{html.escape(s1.hostname or 'node1')} ({html.escape(s1.host)})</span>
            <span style="color:{line_color}; font-weight:700;">{html.escape(transport)} · {state_label}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_consensus_result(consensus: dict) -> None:
    export_dir = Path(consensus["export_dir"])
    n0 = consensus["nodes"]["node0"]
    n1 = consensus["nodes"]["node1"]

    agree = consensus.get("classification_agreement")
    label = str(consensus["consensus_classification"])
    if agree is True:
        banner_cls = "verdict-tumor" if label == "Tumor Detected" else "verdict-clear"
        sub = "Cross-node consensus verified — both nodes returned identical classification."
    elif agree is False:
        banner_cls = "verdict-warn"
        sub = "Cross-node disagreement — inspect per-node segmentation planes below."
    else:
        banner_cls = "verdict-warn"
        sub = "Partial run — one node did not return inference telemetry."

    st.markdown(
        f"""
        <div class="verdict-glass {banner_cls}">
            <div>
                <div style="font-size:1.05rem;font-weight:700;color:#FFFFFF;">Consensus: {html.escape(label)}</div>
                <div style="font-size:0.82rem;color:#CBD5E1;">{html.escape(sub)}</div>
            </div>
            <span class="vol-pill">{html.escape(str(consensus["image_name"]))}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Cross-Node Agreement",
        "100% Agree" if agree is True else ("Disagree" if agree is False else "Incomplete"),
    )
    k2.metric(
        "Mask Dice (Node0 vs Node1)",
        f"{consensus['mask_dice_between_nodes']:.4f}"
        if consensus.get("mask_dice_between_nodes") is not None
        else "n/a",
    )
    k3.metric(
        "Pixel Agreement",
        f"{consensus['pixel_match_pct']:.2f}%"
        if consensus.get("pixel_match_pct") is not None
        else "n/a",
    )
    gt = consensus.get("ground_truth_label") or "Unlabeled Upload"
    k4.metric("Ground Truth", gt)

    # Interactive 3D Plane Stack comparing Input -> Node 0 -> Node 1
    plane_layers: list[dict[str, str]] = []
    preview_path = export_dir / "input_preview.png"
    for p_path, short_lbl, full_lbl in [
        (preview_path, "Input FLAIR", "Plane 1/3 · Input FLAIR MRI"),
        (export_dir / "node0_overlay.png", "Node 0 Mask", "Plane 2/3 · Node 0 Segmentation"),
        (export_dir / "node1_overlay.png", "Node 1 Mask", "Plane 3/3 · Node 1 Segmentation"),
    ]:
        if p_path.exists():
            img = cv2.imread(str(p_path), cv2.IMREAD_COLOR)
            if img is not None:
                rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                plane_layers.append(
                    {"b64": _encode_png_b64(rgb, size=144), "short": short_lbl, "label": full_lbl}
                )
    if len(plane_layers) >= 2:
        _render_3d_slice_stack(
            plane_layers,
            initial_idx=1,
            stage_title="3D Volumetric Inference Plane Stack (Input → Node 0 → Node 1)",
            height=315,
        )

    c_in, c_n0, c_n1 = st.columns(3)
    with c_in:
        st.markdown("**Input MRI Scan**")
        if preview_path.exists():
            st.image(str(preview_path), caption=consensus["image_name"], use_container_width=True)

    for col, title, res, overlay_name in [
        (c_n0, "Node 0 (Master) Prediction", n0, "node0_overlay.png"),
        (c_n1, "Node 1 (Worker) Prediction", n1, "node1_overlay.png"),
    ]:
        with col:
            st.markdown(f"**{title}**")
            if res.get("status") == "ok":
                overlay_path = export_dir / overlay_name
                if overlay_path.exists():
                    st.image(
                        str(overlay_path),
                        caption=f"{res['classification']} · {res['confidence_pct']}% confidence",
                        use_container_width=True,
                    )
            else:
                st.error(f"Node failed: {res.get('error', 'Unknown error')}")

    # Full-width symmetric 2-column telemetry cards aligned cleanly edge-to-edge below images
    t_n0, t_n1 = st.columns(2)
    for t_col, title, res in [
        (t_n0, "Node 0 (Master) Telemetry", n0),
        (t_n1, "Node 1 (Worker) Telemetry", n1),
    ]:
        with t_col:
            if res.get("status") == "ok":
                stage_lbl = str(res.get("escalation_stage", f"res{res.get('image_size', '')}"))
                st.markdown(
                    f"""
                    <div class="sec-eyebrow" style="margin-top:0.45rem;margin-bottom:0.25rem;">{html.escape(title)}</div>
                    <div class="pred-grid" style="margin-top:0;">
                        <div class="pred-cell">
                            <div class="pred-k">Classification</div>
                            <div class="pred-v">{html.escape(str(res['classification']))}</div>
                        </div>
                        <div class="pred-cell">
                            <div class="pred-k">Confidence / Max P</div>
                            <div class="pred-v">{res['confidence_pct']}% · {res['max_tumor_prob']}</div>
                        </div>
                        <div class="pred-cell">
                            <div class="pred-k">Tumor Pixels / Area</div>
                            <div class="pred-v">{res['tumor_pixels']} px ({res['tumor_area_pct']}%)</div>
                        </div>
                        <div class="pred-cell">
                            <div class="pred-k">Latency / Stage</div>
                            <div class="pred-v">{res['inference_time_ms']} ms · ep{res['checkpoint_epoch']} · {html.escape(stage_lbl)}</div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    st.caption(f"Exported artifacts saved to `{export_dir}` and appended to `test exports/classification_history.csv`.")

    dl1, dl2 = st.columns(2)
    report_path = export_dir / "report.png"
    summary_path = export_dir / "consensus_summary.json"
    if report_path.exists():
        dl1.download_button(
            "Download Side-by-Side Report (PNG)",
            data=report_path.read_bytes(),
            file_name=f"{consensus['run_id']}_report.png",
            mime="image/png",
            use_container_width=True,
        )
    if summary_path.exists():
        dl2.download_button(
            "Download Consensus Telemetry (JSON)",
            data=summary_path.read_bytes(),
            file_name=f"{consensus['run_id']}_consensus.json",
            mime="application/json",
            use_container_width=True,
        )


def render_classifier_page(
    nodes: tuple[NodeConfig, NodeConfig],
    cluster_mode: str = "Solo (Local 2-VM)",
    inference_mode: str = "hybrid",
) -> None:
    is_multi = cluster_mode.startswith("Multi-Device")
    _render_section_header(
        "Dual-Node Inference & Verification",
        "MRI Scan Classifier & Consensus Stack",
        "Dispatch an MRI slice to both Node 0 and Node 1 in parallel, inspect the 3D prediction plane stack, and export consensus artifacts.",
    )

    statuses = get_cached_node_statuses(
        nodes[0].host,
        nodes[1].host,
        nodes[0].username,
        nodes[1].username,
        node1_local_vm=not is_multi,
        node1_proxy_jump=nodes[1].proxy_jump,
    )
    is_bg_booting = False
    if not is_multi and not all(s.ready_for_inference for s in statuses):
        auto_state = get_solo_autostart_state()
        if auto_state.get("status") == "running":
            is_bg_booting = True
            st.info(
                "Local Node 0 & Node 1 are booting and syncing in the background — "
                "click **Refresh Node Probes** in ~30–60s once VMs finish starting."
            )
    _render_mesh_link_strip(statuses, is_multi)
    sc1, sc2 = st.columns(2)
    _render_node_status_card(sc1, statuses[0], is_booting=is_bg_booting)
    _render_node_status_card(sc2, statuses[1], is_booting=not is_multi and is_bg_booting)

    btn1, btn2, btn3 = st.columns(3)
    if btn1.button("Refresh Node Probes", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    start_label = (
        "Start Node 0 & Wait for Partner"
        if is_multi
        else "Start Cluster (Solo)"
    )
    if btn2.button(start_label, use_container_width=True):
        spinner_msg = (
            f"Starting Node 0 and waiting up to 120s for Partner Node 1 ({nodes[1].host})..."
            if is_multi
            else "Starting stopped VirtualBox VMs (with boot-reset retry) and syncing assets..."
        )
        with st.spinner(spinner_msg):
            try:
                boot_logs = start_cluster_vms(nodes, headless=True)
                if is_multi:
                    partner_status = wait_for_partner_node(nodes[1], timeout_sec=120)
                    if not partner_status.ssh_reachable:
                        raise TimeoutError(
                            f"Partner Node 1 ({nodes[1].username}@{nodes[1].host}) did not connect within 120s."
                        )
                    boot_logs.append(
                        f"Partner Node 1 ({nodes[1].host}): connected ({partner_status.hostname})"
                    )
                sync_logs = sync_cluster_inference_assets(nodes)
                for line in [*boot_logs, *sync_logs]:
                    st.write(f"- {line}")
                st.success("Cluster ready and synced.")
            except Exception as exc:
                st.error(f"Cluster startup/sync failed: {exc}")
            finally:
                st.cache_data.clear()

    if btn3.button("Sync Model & Scripts", use_container_width=True):
        with st.spinner("Syncing checkpoint and inference scripts across Node 0 and Node 1..."):
            try:
                sync_logs = sync_cluster_inference_assets(nodes)
                st.cache_data.clear()
                for line in sync_logs:
                    st.write(f"- {line}")
                st.success("Sync complete.")
            except Exception as exc:
                st.error(f"Sync failed: {exc}")

    if is_multi:
        with st.expander(
            "Multi-Device Partner Connection Instructions",
            expanded=not statuses[1].ready_for_inference,
        ):
            st.markdown(
                f"1. Set **Node 1 IP / Tailscale Name** in the sidebar to your partner's Tailscale/LAN IP (currently `{nodes[1].host}`) and **Node 1 SSH User** (`{nodes[1].username}`)."
            )
            pub_key = get_local_ssh_public_key()
            if pub_key:
                st.markdown("2. For Dashboard dual-node inference, partner enables SSH and authorizes your key:")
                st.code(
                    f"sudo apt install -y openssh-server && sudo systemctl enable --now ssh && mkdir -p ~/.ssh && chmod 700 ~/.ssh && echo '{pub_key}' >> ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys",
                    language="bash",
                )
            st.markdown("3. For concurrent DDP training across devices, run on Node 0 and Node 1:")
            st.code(
                "bash scripts/join_cluster.sh --master-addr 100.102.161.124 --skip-check",
                language="bash",
            )

    st.divider()

    input_mode = st.radio(
        "MRI Input Source",
        ["Upload MRI Scan Photo", "Select from system testing images/"],
        horizontal=True,
    )

    selected_bytes: bytes | None = None
    selected_name: str = ""
    selected_gt: str = ""
    selected_source_type: str = "uploaded"

    manifest_df = load_system_testing_manifest(SYSTEM_TEST_IMAGES_DIR)
    active_manifest_df = manifest_df
    if not manifest_df.empty and "folder" in manifest_df.columns:
        folders = sorted(manifest_df["folder"].unique().tolist(), key=lambda f: (f != "root", f))
        if len(folders) > 1:
            folder_choice = st.radio(
                "Test Folder",
                ["All Folders", *folders],
                horizontal=True,
                key="system_test_folder_filter",
            )
            if folder_choice != "All Folders":
                active_manifest_df = manifest_df[manifest_df["folder"] == folder_choice].reset_index(
                    drop=True
                )

    if input_mode == "Upload MRI Scan Photo":
        uploaded = st.file_uploader(
            "Upload an MRI scan image (.png, .jpg, .jpeg, .tif, .tiff, .bmp)",
            type=["png", "jpg", "jpeg", "tif", "tiff", "bmp"],
        )
        if uploaded is not None:
            selected_bytes = uploaded.getvalue()
            selected_name = uploaded.name
            selected_source_type = "uploaded"
    else:
        if active_manifest_df.empty:
            st.warning(
                f"No images found in `{SYSTEM_TEST_IMAGES_DIR}`. Run `py -m scripts.prepare_test_images` first."
            )
        else:
            options = active_manifest_df["filename"].tolist()
            chosen_file = st.selectbox(
                f"Curated MRI Test Scans ({len(options)} available in `system testing images/`)",
                options=options,
            )
            row = active_manifest_df[active_manifest_df["filename"] == chosen_file].iloc[0]
            file_path = SYSTEM_TEST_IMAGES_DIR / str(chosen_file)
            selected_bytes = file_path.read_bytes()
            selected_name = str(chosen_file)
            selected_gt = str(row.get("ground_truth_label", "") or "")
            selected_source_type = "system_testing_images"
            st.caption(
                f"Folder: `{row.get('folder', 'root')}` · "
                f"Patient: `{row.get('patient_id', 'unknown')}` · "
                f"Ground Truth: **{selected_gt or 'n/a'}** · "
                f"GT Tumor Pixels: `{row.get('gt_tumor_pixels', 'n/a')}`"
            )

    if selected_bytes is not None:
        preview_col, action_col = st.columns([1, 2])
        preview_u8 = _render_preview_from_bytes(selected_bytes, Path(selected_name).suffix)
        if preview_u8 is not None:
            preview_col.image(preview_u8, caption=f"FLAIR Preview · {selected_name}", use_container_width=True)
        with action_col:
            st.markdown(f"**Selected Scan:** `{selected_name}`")
            st.markdown(
                "Clicking **Classify on Both Nodes & Export Results** dispatches this slice via SSH/SCP to "
                "Node 0 and Node 1 in parallel, runs `MedicalUNet` segmentation, renders the 3D plane stack, "
                "and archives the side-by-side report in `test exports/`."
            )
            if st.button("Classify on Both Nodes & Export Results", type="primary", use_container_width=True):
                with st.spinner(f"Running {inference_mode} inference on Node 0 and Node 1 for {selected_name}..."):
                    consensus = classify_scan_on_both_nodes(
                        scan_bytes=selected_bytes,
                        original_filename=selected_name,
                        source_type=selected_source_type,
                        ground_truth_label=selected_gt,
                        nodes=nodes,
                        test_exports_dir=TEST_EXPORTS_DIR,
                        inference_mode=inference_mode,
                    )
                    st.session_state["latest_classification"] = consensus

    if not active_manifest_df.empty:
        with st.expander("Systematic Batch Classification (`system testing images/`)"):
            st.write(
                f"Run all **{len(active_manifest_df)}** selected MRI scans through both nodes sequentially and export every report to `test exports/`."
            )
            if st.button("Run Batch Test on Selected Folder Images", use_container_width=True):
                progress = st.progress(0.0)
                batch_rows = []
                for idx, row in active_manifest_df.iterrows():
                    fname = str(row["filename"])
                    fpath = SYSTEM_TEST_IMAGES_DIR / fname
                    gt = str(row.get("ground_truth_label", "") or "")
                    progress.progress(
                        (idx + 1) / len(active_manifest_df),
                        text=f"Classifying {fname} ({idx + 1}/{len(active_manifest_df)})...",
                    )
                    res = classify_scan_on_both_nodes(
                        scan_bytes=fpath.read_bytes(),
                        original_filename=fname,
                        source_type="system_testing_batch",
                        ground_truth_label=gt,
                        nodes=nodes,
                        test_exports_dir=TEST_EXPORTS_DIR,
                        inference_mode=inference_mode,
                    )
                    batch_rows.append(
                        {
                            "image_name": fname,
                            "ground_truth": gt,
                            "consensus": res["consensus_classification"],
                            "agree": res["classification_agreement"],
                            "mask_dice": res["mask_dice_between_nodes"],
                            "stage": res["nodes"]["node0"].get("escalation_stage", ""),
                            "node0_ms": res["nodes"]["node0"].get("inference_time_ms"),
                            "node1_ms": res["nodes"]["node1"].get("inference_time_ms"),
                        }
                    )
                    st.session_state["latest_classification"] = res
                st.dataframe(pd.DataFrame(batch_rows), use_container_width=True, hide_index=True)

    if "latest_classification" in st.session_state:
        st.divider()
        st.subheader("Latest Dual-Node Classification Result")
        _render_consensus_result(st.session_state["latest_classification"])


def render_test_exports_page() -> None:
    _render_section_header(
        "Audit & Telemetry Log",
        "Test Exports Archive (`test exports/`)",
        "Browse historical dual-node classification runs, cross-node Dice scores, and side-by-side comparison reports.",
    )
    history_df = load_test_exports_history(TEST_EXPORTS_DIR)
    if history_df.empty:
        st.info(
            "No classification runs exported to `test exports/` yet. Use **MRI Scan Classifier (Both Nodes)** to classify an MRI scan."
        )
        return

    total_runs = len(history_df)
    tumor_runs = int((history_df["consensus_classification"] == "Tumor Detected").sum())
    healthy_runs = int((history_df["consensus_classification"] == "No Tumor Detected").sum())
    agree_series = history_df["classification_agreement"].astype(str)
    agree_count = int((agree_series == "True").sum())

    e1, e2, e3, e4 = st.columns(4)
    e1.metric("Total Test Exports", f"{total_runs}")
    e2.metric("Tumor Detected", f"{tumor_runs}")
    e3.metric("No Tumor Detected", f"{healthy_runs}")
    e4.metric("Cross-Node Agreement", f"{agree_count}/{total_runs}")

    st.dataframe(history_df, use_container_width=True, hide_index=True)

    history_csv = TEST_EXPORTS_DIR / "classification_history.csv"
    if history_csv.exists():
        st.download_button(
            "Download Full History CSV",
            data=history_csv.read_bytes(),
            file_name="classification_history.csv",
            mime="text/csv",
        )

    st.divider()
    run_ids = history_df["run_id"].tolist()
    chosen_run = st.selectbox("Inspect Exported Run", options=run_ids)
    selected_row = history_df[history_df["run_id"] == chosen_run].iloc[0]
    export_dir = Path(str(selected_row["export_dir"]))
    if not export_dir.exists():
        export_dir = TEST_EXPORTS_DIR / str(chosen_run)

    report_path = export_dir / "report.png"
    if report_path.exists():
        st.image(str(report_path), caption=f"Side-by-Side Report: {chosen_run}", use_container_width=True)

    summary_path = export_dir / "consensus_summary.json"
    if summary_path.exists():
        with st.expander("View `consensus_summary.json`"):
            st.json(json.loads(summary_path.read_text(encoding="utf-8")))


running_vms = get_running_vms()
with st.sidebar:
    st.markdown(
        """
        <div style="padding:0.2rem 0 0.65rem 0;">
            <div class="sec-eyebrow" style="margin-bottom:0.1rem;color:#A78BFA;">Volumetric Vision HUD</div>
            <div style="font-family:'Space Grotesk',sans-serif;font-size:1.15rem;font-weight:700;color:#FFFFFF;">Medical ML Console</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    active_page = st.radio(
        "Workspace View",
        [
            "MRI Scan Classifier (Both Nodes)",
            "Test Exports Archive",
            "Scaling & Convergence",
            "Tumor Mask Overlays",
            "Dataset Slice Explorer",
            "Topology & Launch Commands",
        ],
        label_visibility="collapsed",
    )

    st.divider()
    st.markdown('<div class="sec-eyebrow">Cluster Topology</div>', unsafe_allow_html=True)
    cluster_mode = st.radio(
        "Cluster Mode",
        ["Solo (Local 2-VM)", "Multi-Device (Partner Node 1)"],
        label_visibility="collapsed",
    )

    if cluster_mode.startswith("Solo"):
        auto_state = get_solo_autostart_state()
    else:
        auto_state = {"status": "idle", "logs": [], "error": None}

    if auto_state.get("status") == "running":
        st.caption("Auto-starting & syncing local Node 0 + Node 1 in background...")
    elif auto_state.get("status") == "error" and auto_state.get("error"):
        st.warning(f"Background auto-start note: {auto_state['error']}")

    if running_vms is None:
        st.info("VirtualBox status unavailable on this host.")
    else:
        vms_to_show = (
            ("Ubuntu-DDP-Node0",)
            if cluster_mode.startswith("Multi-Device")
            else ("Ubuntu-DDP-Node0", "Ubuntu-DDP-Node1")
        )
        for vm_name in vms_to_show:
            is_up = vm_name in running_vms
            dot_cls = "ready" if is_up else "warn"
            state_txt = "Running" if is_up else "Stopped"
            st.markdown(
                f'<div class="sidebar-vm"><span>{html.escape(vm_name)}</span>'
                f'<span class="led-badge {dot_cls}"><span class="led-dot {dot_cls}"></span>{state_txt}</span></div>',
                unsafe_allow_html=True,
            )

    if st.button("Refresh Data & VM Status", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    with st.expander("Node SSH Settings", expanded=cluster_mode.startswith("Multi-Device")):
        node0_host_in = st.text_input("Node 0 IP", value=DEFAULT_NODES[0].host)
        node0_user_in = st.text_input("Node 0 SSH User", value=DEFAULT_NODES[0].username)
        node1_host_in = st.text_input(
            "Node 1 IP / Tailscale Name",
            value="medical-node1" if cluster_mode.startswith("Multi-Device") else DEFAULT_NODES[1].host,
        )
        node1_user_in = st.text_input("Node 1 SSH User", value=DEFAULT_NODES[1].username)
        jump_via_node0 = False
        if cluster_mode.startswith("Multi-Device"):
            jump_via_node0 = st.checkbox(
                "Relay Node 1 SSH via Node 0 (use if Tailscale is only inside VMs)",
                value=True,
            )

    st.divider()
    st.markdown('<div class="sec-eyebrow">Inference Profile</div>', unsafe_allow_html=True)
    infer_profile_label = st.radio(
        "Inference Speed Profile",
        [
            "Hybrid (128 → 256 Smart)",
            "Fast (128×128 Light)",
            "Precision (256×256 Full)",
        ],
        label_visibility="collapsed",
        help="Hybrid runs fast 128×128 (~0.2s) and automatically escalates borderline/tiny lesions to 256×256.",
    )
    infer_mode_map = {
        "Hybrid (128 → 256 Smart)": "hybrid",
        "Fast (128×128 Light)": "fast",
        "Precision (256×256 Full)": "precision",
    }
    selected_infer_mode = infer_mode_map[infer_profile_label]

    st.divider()
    st.markdown('<div class="sec-eyebrow">Dashboard Launcher</div>', unsafe_allow_html=True)
    st.code("launch_dashboard.bat", language="bat")


proxy_jump_val = (
    f"{(node0_user_in.strip() or DEFAULT_NODES[0].username)}@{(node0_host_in.strip() or DEFAULT_NODES[0].host)}"
    if (cluster_mode.startswith("Multi-Device") and jump_via_node0)
    else ""
)
node_configs = _build_node_configs(
    node0_host_in,
    node1_host_in,
    node0_user_in,
    node1_user_in,
    node1_local_vm=not cluster_mode.startswith("Multi-Device"),
    node1_proxy_jump=proxy_jump_val,
)
combined_runs, summary_df = load_run_metrics()
dataset_index = get_dataset_index()

mode_pill = "MULTI-DEVICE · TAILSCALE" if cluster_mode.startswith("Multi-Device") else "SOLO · LOCAL 2-VM"
st.markdown(
    f"""
    <div class="vol-hero">
        <div>
            <div class="vol-eyebrow">Volumetric Neural Imaging · 3D Spatial HUD</div>
            <h1 class="vol-title">Distributed Medical Vision &amp; MRI Segmentation</h1>
            <div class="vol-sub">PyTorch DistributedDataParallel (Gloo CPU) · Multi-Node FLAIR Brain MRI Cluster</div>
        </div>
        <div class="vol-pills">
            <span class="vol-pill">{html.escape(mode_pill)}</span>
            <span class="vol-pill violet">{html.escape(infer_profile_label)}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

col1, col2, col3, col4 = st.columns(4)
if not summary_df.empty and "speedup_vs_single" in summary_df.columns:
    ddp_rows = summary_df[summary_df["world_size"] > 1]
    best_speedup_num = (
        float(ddp_rows["speedup_vs_single"].max())
        if not ddp_rows.empty and pd.notna(ddp_rows["speedup_vs_single"].max())
        else None
    )
    peak_tp_val = (
        float(combined_runs.groupby("run_label")["throughput_img_per_sec"].mean().max())
        if not combined_runs.empty
        else float(summary_df["mean_throughput_img_per_sec"].max())
    )
    best_dice_val = (
        float(combined_runs["val_dice"].max())
        if not combined_runs.empty
        else float(summary_df["best_val_dice"].max())
    )
    speedup_txt = f"{best_speedup_num:.2f}x" if best_speedup_num is not None else "n/a"
    speedup_frac = min(1.0, (best_speedup_num or 1.0) / 5.0)
    tp_txt = f"{peak_tp_val:.2f} img/s"
    tp_frac = min(1.0, peak_tp_val / 10.0)
    dice_txt = f"{best_dice_val:.4f}"
    dice_frac = max(0.05, min(1.0, best_dice_val))
else:
    speedup_txt, speedup_frac = "n/a", 0.1
    tp_txt, tp_frac = "n/a", 0.1
    dice_txt, dice_frac = "n/a", 0.1

patient_count = len({item["patient_id"] for item in dataset_index}) if dataset_index else 0
_render_radial_gauge_card(col1, "Val Dice", dice_txt, "Global Validation", dice_frac, "#38BDF8")
_render_radial_gauge_card(col2, "Throughput", tp_txt, "Peak Epoch Rate", tp_frac, "#A78BFA")
_render_radial_gauge_card(col3, "Speedup", speedup_txt, "2-Node vs Single", speedup_frac, "#34D399")
_render_radial_gauge_card(
    col4,
    "Cohort",
    f"{len(dataset_index):,}",
    f"{patient_count} LGG Patients",
    1.0 if dataset_index else 0.1,
    "#818CF8",
)

st.divider()

if active_page == "MRI Scan Classifier (Both Nodes)":
    render_classifier_page(
        node_configs,
        cluster_mode=cluster_mode,
        inference_mode=selected_infer_mode,
    )

elif active_page == "Test Exports Archive":
    render_test_exports_page()

elif active_page == "Scaling & Convergence":
    _render_section_header(
        "Training Benchmarks",
        "Scaling & Convergence Telemetry",
        "Per-epoch Dice-CE loss, global validation Dice, epoch wall-time, and cluster throughput from results/.",
    )
    if summary_df.empty or combined_runs.empty:
        st.info(
            "No benchmark CSVs found in `results/` yet. Run `train_medical_ddp.py` first."
        )
    else:
        st.dataframe(summary_df, use_container_width=True, hide_index=True)

        c1, c2 = st.columns(2)
        with c1:
            loss_chart = _style_chart(
                alt.Chart(combined_runs)
                .mark_line(point=alt.OverlayMarkDef(size=65), strokeWidth=2.5)
                .encode(
                    x=alt.X("epoch:Q", title="Epoch"),
                    y=alt.Y("val_loss:Q", title="Validation Dice-CE Loss"),
                    color=alt.Color("run_label:N", title="Run", scale=alt.Scale(range=CHART_PALETTE)),
                    tooltip=["run_label", "epoch", "train_loss", "val_loss", "val_dice"],
                )
                .properties(title="Validation Loss vs. Epoch", height=320)
            )
            st.altair_chart(loss_chart, use_container_width=True)

        with c2:
            dice_chart = _style_chart(
                alt.Chart(combined_runs)
                .mark_line(point=alt.OverlayMarkDef(size=65), strokeWidth=2.5)
                .encode(
                    x=alt.X("epoch:Q", title="Epoch"),
                    y=alt.Y("val_dice:Q", title="Validation Dice Score", scale=alt.Scale(domain=[0, 1])),
                    color=alt.Color("run_label:N", title="Run", scale=alt.Scale(range=CHART_PALETTE)),
                    tooltip=["run_label", "epoch", "val_dice", "val_iou", "val_pixel_acc"],
                )
                .properties(title="Validation Dice Score vs. Epoch", height=320)
            )
            st.altair_chart(dice_chart, use_container_width=True)

        c3, c4 = st.columns(2)
        with c3:
            time_chart = _style_chart(
                alt.Chart(summary_df)
                .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, size=48)
                .encode(
                    x=alt.X("label:N", title="Configuration"),
                    y=alt.Y("mean_epoch_time_sec:Q", title="Mean Epoch Time (sec)"),
                    color=alt.Color("label:N", legend=None, scale=alt.Scale(range=CHART_PALETTE)),
                    tooltip=["label", "world_size", "mean_epoch_time_sec", "speedup_vs_single"],
                )
                .properties(title="Mean Epoch Time (sec)", height=300)
            )
            st.altair_chart(time_chart, use_container_width=True)

        with c4:
            tp_chart = _style_chart(
                alt.Chart(summary_df)
                .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, size=48)
                .encode(
                    x=alt.X("label:N", title="Configuration"),
                    y=alt.Y("mean_throughput_img_per_sec:Q", title="Throughput (images/sec)"),
                    color=alt.Color("label:N", legend=None, scale=alt.Scale(range=CHART_PALETTE)),
                    tooltip=["label", "world_size", "mean_throughput_img_per_sec"],
                )
                .properties(title="Training Throughput (img/s)", height=300)
            )
            st.altair_chart(tp_chart, use_container_width=True)

elif active_page == "Tumor Mask Overlays":
    _render_section_header(
        "Validation Segmentation",
        "Tumor Mask Overlays",
        "Three-panel FLAIR input, ground truth tumor mask, and MedicalUNet prediction comparisons.",
    )
    overlay_files = sorted(OVERLAYS_DIR.glob("*.png")) if OVERLAYS_DIR.exists() else []
    if not overlay_files:
        st.info(
            "No prediction overlays found in `results/overlays/` yet. Run `python3 -m scripts.predict_overlay` on Node 0 and sync `results/`."
        )
    else:
        selected_name = st.selectbox(
            f"Select Validation Overlay ({len(overlay_files)} slices)",
            options=[p.name for p in overlay_files],
        )
        selected_path = OVERLAYS_DIR / selected_name
        st.image(str(selected_path), caption=selected_name, use_container_width=True)

        with st.expander("Gallery: View All Overlays"):
            cols = st.columns(2)
            for idx, img_path in enumerate(overlay_files):
                cols[idx % 2].image(str(img_path), caption=img_path.name, use_container_width=True)

elif active_page == "Dataset Slice Explorer":
    _render_section_header(
        "Volumetric Cohort Explorer",
        "3D Patient Slice Stack & Ground Truth",
        "Scrub through real axial FLAIR MRI volumes in 3D isometric space and inspect tumor mask overlays.",
    )
    if not dataset_index:
        st.warning(f"Dataset not found at `{DATA_DIR}`.")
    else:
        df_idx = pd.DataFrame(dataset_index)
        patients = sorted(df_idx["patient_id"].unique().tolist())
        chosen_patient = st.selectbox("Patient ID", patients)
        patient_slices = df_idx[df_idx["patient_id"] == chosen_patient].reset_index(drop=True)
        slice_idx = st.slider(
            "Center Axial Slice Index",
            min_value=0,
            max_value=max(0, len(patient_slices) - 1),
            value=min(len(patient_slices) // 2, max(0, len(patient_slices) - 1)),
        )

        # Build up to 7 neighboring real axial slices for the 3D isometric stack
        start_i = max(0, slice_idx - 3)
        end_i = min(len(patient_slices), slice_idx + 4)
        stack_layers: list[dict[str, str]] = []
        active_rel = 0
        for rel_pos, abs_i in enumerate(range(start_i, end_i)):
            s_row = patient_slices.iloc[abs_i]
            s_chw, m_hw = preprocess_scan_and_mask(
                s_row["scan_path"], s_row["mask_path"], image_size=128, in_channels=1, apply_denoise=False
            )
            s_u8 = np.clip(
                (s_chw[0] - s_chw[0].min()) / (s_chw[0].max() - s_chw[0].min() + 1e-6) * 255.0,
                0,
                255,
            ).astype(np.uint8)
            s_rgb = cv2.cvtColor(s_u8, cv2.COLOR_GRAY2RGB)
            if m_hw.sum() > 0:
                ov = s_rgb.copy()
                ov[m_hw == 1] = [56, 189, 248]
                s_rgb = cv2.addWeighted(s_rgb, 0.58, ov, 0.42, 0)
            if abs_i == slice_idx:
                active_rel = rel_pos
            stack_layers.append(
                {
                    "b64": _encode_png_b64(s_rgb, size=128),
                    "short": f"#{abs_i + 1} · {int(m_hw.sum())}px",
                    "label": f"Slice {abs_i + 1}/{len(patient_slices)} · Tumor {int(m_hw.sum())} px",
                }
            )

        _render_3d_slice_stack(
            stack_layers,
            initial_idx=active_rel,
            stage_title=f"3D Axial Slice Stack · {chosen_patient}",
            height=320,
        )

        row = patient_slices.iloc[slice_idx]
        scan_chw, mask_hw = preprocess_scan_and_mask(
            row["scan_path"], row["mask_path"], image_size=256, in_channels=1, apply_denoise=False
        )
        scan_u8 = np.clip(
            (scan_chw[0] - scan_chw[0].min()) / (scan_chw[0].max() - scan_chw[0].min() + 1e-6) * 255.0,
            0,
            255,
        ).astype(np.uint8)
        rgb = cv2.cvtColor(scan_u8, cv2.COLOR_GRAY2RGB)
        overlay = rgb.copy()
        overlay[mask_hw == 1] = [46, 204, 113]
        blended = cv2.addWeighted(rgb, 0.65, overlay, 0.35, 0)

        sc1, sc2 = st.columns(2)
        sc1.image(scan_u8, caption=f"FLAIR MRI: {row['scan_name']}", use_container_width=True)
        sc2.image(
            blended,
            caption=f"Ground Truth Tumor Mask (tumor pixels: {int(mask_hw.sum())})",
            use_container_width=True,
        )

elif active_page == "Topology & Launch Commands":
    _render_section_header(
        "Distributed Orchestration",
        "Topology & Launch Command Builder",
        "Generate ready-to-run torchrun commands for Host-Only local clusters or Tailscale/LAN multi-device training.",
    )
    mode = st.radio(
        "Cluster Network Mode",
        ["Host-Only (Single Laptop Multi-VM)", "Tailscale / Bridged LAN (Multi-Device)"],
        horizontal=True,
    )
    default_ip = "192.168.56.101" if "Host-Only" in mode else "100.102.161.124"
    col_a, col_b, col_c, col_d = st.columns(4)
    master_ip = col_a.text_input("Master IP (Node 0)", value=default_ip)
    nnodes = col_b.number_input("Total VMs (NNODES)", min_value=2, max_value=8, value=2)
    threads = col_c.number_input("OMP_NUM_THREADS", min_value=1, max_value=8, value=1)
    epochs_in = col_d.number_input("Epochs", min_value=1, max_value=100, value=15)

    st.markdown("**Node 0 (Master, Rank 0 — Your Machine):**")
    st.code(
        f"MASTER_ADDR={master_ip} NNODES={nnodes} OMP_NUM_THREADS={threads} bash scripts/run_master.sh --epochs {epochs_in}",
        language="bash",
    )
    st.markdown("**Node 1+ (Worker, Rank 1..N-1 — Second VM or Partner Device):**")
    st.code(
        f"MASTER_ADDR={master_ip} NNODES={nnodes} NODE_RANK=1 OMP_NUM_THREADS={threads} bash scripts/join_cluster.sh --epochs {epochs_in}",
        language="bash",
    )
    if "Multi-Device" in mode:
        st.info(
            "Cross-Network Tip: Over Tailscale (`100.102.161.124`), `join_cluster.sh` automatically selects `tailscale0` on any Wi-Fi or college network. "
            "Launch `launch_dashboard.bat` to boot local VMs automatically before switching to Multi-Device mode."
        )
