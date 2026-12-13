"""Aplikasi Streamlit Penghitungan Otomatis Benih Ikan."""

from __future__ import annotations

import io
import pathlib
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from core.pipeline import (
    list_sample_test_images,
    load_models,
    run_inference,
)

BASE_DIR = pathlib.Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output"
DATASET_DIR = BASE_DIR / "dataset"

# Ocean-Tech SaaS Design Tokens (Stripe + Roboflow + Supabase inspired)
NAVY_SB = "#0B1E36"
NAVY_SB_SURFACE = "#132C4E"
NAVY_SB_BORDER = "#1E3A5F"
INK = "#0F172A"
INK_MUTED = "#475569"
INK_SUBTLE = "#64748B"
SURFACE = "#FFFFFF"
BG_CANVAS = "#F1F5F9"
BG_SUBTLE = "#E2E8F0"
BORDER = "#E2E8F0"
BORDER_STRONG = "#CBD5E1"

OCEAN = "#0284C7"
OCEAN_SOFT = "#E0F2FE"
TEAL = "#0D9488"
TEAL_SOFT = "#CCFBF1"
AMBER = "#D97706"
AMBER_SOFT = "#FEF3C7"
INDIGO = "#4F46E5"
INDIGO_SOFT = "#E0E7FF"
EMERALD = "#059669"
CYAN_BRIGHT = "#22D3EE"

# Custom SVG Page Icon (zero emoji)
PAGE_ICON_SVG = (
    "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E"
    "%3Crect width='32' height='32' rx='8' fill='%230B1E36'/%3E"
    "%3Cpath d='M8 16c1.5-4 6-6.5 10-6.5s7 2.5 8 6.5c-1 4-4 6.5-8 6.5S9.5 20 8 16Z' "
    "fill='none' stroke='%2322D3EE' stroke-width='2'/%3E"
    "%3Ccircle cx='21' cy='15' r='1.3' fill='%2322D3EE'/%3E"
    "%3Cpath d='M8 13.5L5 11v10l3-2.5' fill='none' stroke='%2322D3EE' stroke-width='2' "
    "stroke-linecap='round' stroke-linejoin='round'/%3E%3C/svg%3E"
)

# Crisp Lucide-style inline SVG icons
ICON_FISH = (
    '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M6.5 12c.94-3.46 4.94-6 8.5-6 3.56 0 6.06 2.54 7 6-.94 3.47-3.44 6-7 6s-7.56-2.53-8.5-6Z"/>'
    '<path d="M18 12v.5"/><path d="M16 17.93a9.77 9.77 0 0 1 0-11.86"/>'
    '<path d="M7 10.67C7 8 5.58 5.97 2.73 5.5c-1 1.5-1 5 .23 6.5-1.24 1.5-1.24 5-.23 6.5C5.58 18.03 7 16 7 13.33"/>'
    "</svg>"
)
ICON_SCAN = (
    '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M3 7V5a2 2 0 0 1 2-2h2"/><path d="M17 3h2a2 2 0 0 1 2 2v2"/>'
    '<path d="M21 17v2a2 2 0 0 1-2 2h-2"/><path d="M7 21H5a2 2 0 0 1-2-2v-2"/>'
    '<circle cx="12" cy="12" r="3"/>'
    "</svg>"
)
ICON_LAYERS = (
    '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="m12.83 2.18a2 2 0 0 0-1.66 0L2.6 6.08a1 1 0 0 0 0 1.83l8.58 3.91a2 2 0 0 0 1.66 0l8.58-3.9a1 1 0 0 0 0-1.83Z"/>'
    '<path d="m22 17.65-9.17 4.16a2 2 0 0 1-1.66 0L2 17.65"/>'
    '<path d="m22 12.65-9.17 4.16a2 2 0 0 1-1.66 0L2 12.65"/>'
    "</svg>"
)
ICON_FILTER = (
    '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
    '<polygon points="22 3 2 3 10 12.46 10 19 14 21 14 12.46 22 3"/>'
    "</svg>"
)
ICON_CLOCK = (
    '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
    '<circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/>'
    "</svg>"
)
ICON_TARGET = (
    '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
    '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>'
    "</svg>"
)
ICON_CHECK = (
    '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/>'
    "</svg>"
)
ICON_INFO = (
    '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
    '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/>'
    "</svg>"
)
ICON_CPU = (
    '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
    '<rect width="16" height="16" x="4" y="4" rx="2"/><rect width="6" height="6" x="9" y="9" rx="1"/>'
    '<path d="M15 2v2"/><path d="M15 20v2"/><path d="M2 15h2"/><path d="M2 9h2"/>'
    '<path d="M20 15h2"/><path d="M20 9h2"/><path d="M9 2v2"/><path d="M9 20v2"/>'
    "</svg>"
)
ICON_USERS = (
    '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/>'
    '<path d="M22 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/>'
    "</svg>"
)
ICON_IMAGE = (
    '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
    '<rect width="18" height="18" x="3" y="3" rx="2" ry="2"/><circle cx="9" cy="9" r="2"/>'
    '<path d="m21 15-3.086-3.086a2 2 0 0 0-2.828 0L6 21"/>'
    "</svg>"
)
ICON_SLIDERS = (
    '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
    '<line x1="4" x2="4" y1="21" y2="14"/><line x1="4" x2="4" y1="10" y2="3"/>'
    '<line x1="12" x2="12" y1="21" y2="12"/><line x1="12" x2="12" y1="8" y2="3"/>'
    '<line x1="20" x2="20" y1="21" y2="16"/><line x1="20" x2="20" y1="12" y2="3"/>'
    '<line x1="2" x2="6" y1="14" y2="14"/><line x1="10" x2="14" y1="8" y2="8"/>'
    '<line x1="18" x2="22" y1="16" y2="16"/>'
    "</svg>"
)


st.set_page_config(
    page_title="Hitung Benih Ikan · PCD UHO",
    page_icon=PAGE_ICON_SVG,
    layout="wide",
    initial_sidebar_state="expanded",
)


def _inject_design_css() -> None:
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

        html, body, [class*="css"] {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
            -webkit-font-smoothing: antialiased;
        }}
        .stApp {{
            background-color: {BG_CANVAS};
            color: {INK};
        }}
        header[data-testid="stHeader"] {{
            background: transparent !important;
        }}
        .block-container {{
            padding-top: 1.25rem !important;
            padding-bottom: 2.5rem !important;
            max-width: 1340px;
        }}

        /* Deep Ocean Navy Sidebar */
        section[data-testid="stSidebar"] {{
            background-color: {NAVY_SB};
            border-right: 1px solid {NAVY_SB_BORDER};
        }}
        section[data-testid="stSidebar"] .block-container {{
            padding-top: 1.25rem !important;
        }}
        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] label,
        section[data-testid="stSidebar"] span {{
            color: #E2E8F0 !important;
        }}
        section[data-testid="stSidebar"] [data-baseweb="select"] > div {{
            background-color: {NAVY_SB_SURFACE} !important;
            border: 1px solid #2A4A73 !important;
            border-radius: 8px !important;
        }}
        section[data-testid="stSidebar"] [data-baseweb="select"] span {{
            color: #F8FAFC !important;
            font-size: 13px !important;
        }}
        section[data-testid="stSidebar"] [data-baseweb="select"] svg {{
            fill: #94A3B8 !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stFileUploader"] section {{
            background-color: {NAVY_SB_SURFACE};
            border: 1.5px dashed #38BDF8;
            border-radius: 10px;
        }}
        section[data-testid="stSidebar"] [data-testid="stFileUploader"] button {{
            background-color: {OCEAN} !important;
            color: #FFFFFF !important;
            border: none !important;
            border-radius: 6px !important;
            font-weight: 600 !important;
        }}
        section[data-testid="stSidebar"] [data-baseweb="slider"] div[role="slider"] {{
            background-color: {CYAN_BRIGHT} !important;
            border-color: #FFFFFF !important;
        }}

        .sb-brand {{
            display: flex;
            align-items: center;
            gap: 11px;
            padding-bottom: 14px;
            margin-bottom: 14px;
            border-bottom: 1px solid {NAVY_SB_BORDER};
        }}
        .sb-brand-icon {{
            width: 36px;
            height: 36px;
            border-radius: 9px;
            background: linear-gradient(135deg, {OCEAN} 0%, {TEAL} 100%);
            color: #FFFFFF;
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
            box-shadow: 0 2px 8px rgba(2, 132, 199, 0.35);
        }}
        .sb-brand-title {{
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 14.5px;
            font-weight: 700;
            color: #FFFFFF;
            line-height: 1.2;
        }}
        .sb-brand-sub {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 11px;
            color: #7DD3FC;
            margin-top: 2px;
        }}
        .sb-sec-hdr {{
            display: flex;
            align-items: center;
            gap: 6px;
            font-size: 11px;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: #94A3B8;
            margin: 16px 0 6px 0;
        }}
        .sb-sec-hdr svg {{
            color: {CYAN_BRIGHT};
        }}
        .sb-arch-card {{
            background: {NAVY_SB_SURFACE};
            border: 1px solid {NAVY_SB_BORDER};
            border-radius: 10px;
            padding: 12px 13px;
            margin-top: 18px;
        }}
        .sb-arch-title {{
            font-size: 12px;
            font-weight: 600;
            color: #F8FAFC;
        }}
        .sb-arch-sub {{
            font-size: 11px;
            color: #94A3B8;
            margin-top: 2px;
        }}
        .sb-tag-row {{
            display: flex;
            flex-wrap: wrap;
            gap: 5px;
            margin-top: 9px;
        }}
        .sb-tag {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 10.5px;
            font-weight: 500;
            color: #BAE6FD;
            background: rgba(2, 132, 199, 0.18);
            border: 1px solid rgba(56, 189, 248, 0.28);
            border-radius: 5px;
            padding: 2px 7px;
        }}

        /* Top Header Card (clean 1-row structure, no wrapping) */
        .app-header {{
            background: {SURFACE};
            border: 1px solid {BORDER};
            border-left: 4px solid {OCEAN};
            border-radius: 12px;
            padding: 16px 20px;
            margin-bottom: 14px;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 16px;
        }}
        .app-header-left {{
            display: flex;
            align-items: center;
            gap: 14px;
            min-width: 0;
        }}
        .app-emblem {{
            width: 42px;
            height: 42px;
            border-radius: 10px;
            background: linear-gradient(135deg, {NAVY_SB} 0%, {OCEAN} 100%);
            color: #FFFFFF;
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }}
        .app-eyebrow {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 11px;
            font-weight: 600;
            color: {OCEAN};
            letter-spacing: 0.04em;
        }}
        .app-title {{
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 21px;
            font-weight: 800;
            letter-spacing: -0.02em;
            color: {INK};
            margin: 1px 0 2px 0;
            line-height: 1.2;
        }}
        .app-subtitle {{
            font-size: 12.5px;
            color: {INK_SUBTLE};
            margin: 0;
        }}
        .status-chip {{
            display: inline-flex;
            align-items: center;
            gap: 7px;
            background: #ECFDF5;
            border: 1px solid #A7F3D0;
            border-radius: 999px;
            padding: 6px 12px;
            font-size: 12px;
            font-weight: 600;
            color: #065F46;
            white-space: nowrap;
            flex-shrink: 0;
        }}
        .status-dot {{
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background: {EMERALD};
        }}

        /* Pill Navigation Tabs with Custom SVG Icons */
        .stTabs [data-baseweb="tab-list"] {{
            gap: 8px;
            background: {SURFACE};
            border: 1px solid {BORDER};
            border-radius: 10px;
            padding: 5px;
            margin-bottom: 16px;
            width: fit-content;
        }}
        .stTabs [data-baseweb="tab"] {{
            background: transparent !important;
            border: none !important;
            border-radius: 7px !important;
            padding: 7px 14px !important;
            font-size: 13px !important;
            font-weight: 500 !important;
            color: {INK_MUTED} !important;
            gap: 7px;
        }}
        .stTabs [data-baseweb="tab"]:hover {{
            background: {BG_CANVAS} !important;
            color: {INK} !important;
        }}
        .stTabs [aria-selected="true"] {{
            background: {NAVY_SB} !important;
            color: #FFFFFF !important;
            font-weight: 600 !important;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.12);
        }}
        .stTabs [data-baseweb="tab-highlight"],
        .stTabs [data-baseweb="tab-border"] {{
            display: none !important;
        }}
        /* Inject SVG icons into each tab label via ::before */
        .stTabs [data-baseweb="tab"]::before {{
            content: "";
            display: inline-block;
            width: 15px;
            height: 15px;
            background-color: currentColor;
            -webkit-mask-size: contain;
            mask-size: contain;
            -webkit-mask-repeat: no-repeat;
            mask-repeat: no-repeat;
            -webkit-mask-position: center;
            mask-position: center;
        }}
        .stTabs [data-baseweb="tab"]:nth-child(1)::before {{
            -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M3 7V5a2 2 0 0 1 2-2h2'/%3E%3Cpath d='M17 3h2a2 2 0 0 1 2 2v2'/%3E%3Cpath d='M21 17v2a2 2 0 0 1-2 2h-2'/%3E%3Cpath d='M7 21H5a2 2 0 0 1-2-2v-2'/%3E%3Ccircle cx='12' cy='12' r='3'/%3E%3C/svg%3E");
            mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M3 7V5a2 2 0 0 1 2-2h2'/%3E%3Cpath d='M17 3h2a2 2 0 0 1 2 2v2'/%3E%3Cpath d='M21 17v2a2 2 0 0 1-2 2h-2'/%3E%3Cpath d='M7 21H5a2 2 0 0 1-2-2v-2'/%3E%3Ccircle cx='12' cy='12' r='3'/%3E%3C/svg%3E");
        }}
        .stTabs [data-baseweb="tab"]:nth-child(2)::before {{
            -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M3 3v18h18'/%3E%3Cpath d='M18 17V9'/%3E%3Cpath d='M13 17V5'/%3E%3Cpath d='M8 17v-3'/%3E%3C/svg%3E");
            mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M3 3v18h18'/%3E%3Cpath d='M18 17V9'/%3E%3Cpath d='M13 17V5'/%3E%3Cpath d='M8 17v-3'/%3E%3C/svg%3E");
        }}
        .stTabs [data-baseweb="tab"]:nth-child(3)::before {{
            -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Crect width='16' height='16' x='4' y='4' rx='2'/%3E%3Crect width='6' height='6' x='9' y='9' rx='1'/%3E%3Cpath d='M15 2v2'/%3E%3Cpath d='M15 20v2'/%3E%3Cpath d='M2 15h2'/%3E%3Cpath d='M2 9h2'/%3E%3Cpath d='M20 15h2'/%3E%3Cpath d='M20 9h2'/%3E%3C/svg%3E");
            mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Crect width='16' height='16' x='4' y='4' rx='2'/%3E%3Crect width='6' height='6' x='9' y='9' rx='1'/%3E%3Cpath d='M15 2v2'/%3E%3Cpath d='M15 20v2'/%3E%3Cpath d='M2 15h2'/%3E%3Cpath d='M2 9h2'/%3E%3Cpath d='M20 15h2'/%3E%3Cpath d='M20 9h2'/%3E%3C/svg%3E");
        }}

        /* KPI Cards with Functional Top Color Accent */
        .kpi-card {{
            background: {SURFACE};
            border: 1px solid {BORDER};
            border-top: 3px solid var(--kpi-accent, {OCEAN});
            border-radius: 10px;
            padding: 14px 16px;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
            height: 100%;
        }}
        .kpi-top {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 8px;
        }}
        .kpi-lbl {{
            font-size: 12px;
            font-weight: 600;
            color: {INK_SUBTLE};
        }}
        .kpi-icon {{
            width: 30px;
            height: 30px;
            border-radius: 8px;
            background: var(--kpi-soft, {OCEAN_SOFT});
            color: var(--kpi-accent, {OCEAN});
            display: flex;
            align-items: center;
            justify-content: center;
        }}
        .kpi-val {{
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-variant-numeric: tabular-nums;
            font-size: 27px;
            font-weight: 800;
            letter-spacing: -0.02em;
            color: {INK};
            line-height: 1.15;
        }}
        .kpi-card.ocean .kpi-val {{
            color: {OCEAN};
        }}
        .kpi-sub {{
            font-size: 12px;
            color: {INK_SUBTLE};
            margin-top: 6px;
            font-variant-numeric: tabular-nums;
        }}

        /* Ground Truth Verification Bar */
        .gt-bar {{
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 10px;
            padding: 10px 14px;
            border-radius: 10px;
            margin-top: 12px;
            font-size: 13px;
            border: 1px solid;
        }}
        .gt-bar.exact {{
            background: #ECFDF5;
            border-color: #A7F3D0;
            color: #065F46;
        }}
        .gt-bar.close {{
            background: #E0F2FE;
            border-color: #BAE6FD;
            color: #075985;
        }}
        .gt-bar.warn {{
            background: #FEF3C7;
            border-color: #FDE68A;
            color: #92400E;
        }}
        .gt-bar-left {{
            display: flex;
            align-items: center;
            gap: 8px;
            font-weight: 600;
        }}
        .gt-pills {{
            display: flex;
            flex-wrap: wrap;
            gap: 6px;
        }}
        .gt-pill {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 11.5px;
            font-weight: 600;
            background: rgba(255, 255, 255, 0.72);
            padding: 2px 9px;
            border-radius: 6px;
            font-variant-numeric: tabular-nums;
        }}

        /* Section Headers */
        .sec-head {{
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 8px;
            margin: 22px 0 10px 0;
        }}
        .sec-title-wrap {{
            display: flex;
            align-items: center;
            gap: 8px;
        }}
        .sec-icon {{
            color: {OCEAN};
            display: flex;
            align-items: center;
        }}
        .sec-title {{
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 15.5px;
            font-weight: 700;
            color: {INK};
            letter-spacing: -0.01em;
        }}
        .sec-desc {{
            font-size: 12.5px;
            color: {INK_SUBTLE};
        }}
        .legend-row {{
            display: inline-flex;
            align-items: center;
            gap: 12px;
            background: {SURFACE};
            border: 1px solid {BORDER};
            padding: 4px 11px;
            border-radius: 999px;
            font-size: 11.5px;
            font-weight: 500;
            color: {INK_MUTED};
        }}
        .legend-item {{
            display: inline-flex;
            align-items: center;
            gap: 5px;
        }}
        .dot {{
            width: 8px;
            height: 8px;
            border-radius: 2px;
            display: inline-block;
        }}

        /* Panel Headers inside st.container(border=True) */
        [data-testid="stVerticalBlockBorderWrapper"] {{
            background-color: {SURFACE} !important;
            border-color: {BORDER} !important;
            border-radius: 10px !important;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        }}
        .panel-hdr {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding-bottom: 8px;
            margin-bottom: 10px;
            border-bottom: 1px solid {BORDER};
        }}
        .panel-title {{
            font-size: 13px;
            font-weight: 600;
            color: {INK};
        }}
        .panel-meta {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 11px;
            color: {INK_SUBTLE};
        }}
        .step-badge {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 11px;
            font-weight: 600;
            color: {OCEAN};
            background: {OCEAN_SOFT};
            padding: 2px 8px;
            border-radius: 5px;
        }}

        /* Info / Architecture Cards */
        .info-card {{
            background: {SURFACE};
            border: 1px solid {BORDER};
            border-top: 3px solid {OCEAN};
            border-radius: 10px;
            padding: 18px 20px;
            height: 100%;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        }}
        .info-card.teal {{
            border-top-color: {TEAL};
        }}
        .info-card-hdr {{
            display: flex;
            align-items: center;
            gap: 8px;
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 14.5px;
            font-weight: 700;
            color: {INK};
            margin-bottom: 10px;
        }}
        .info-card-hdr svg {{
            color: {OCEAN};
        }}
        .info-card.teal .info-card-hdr svg {{
            color: {TEAL};
        }}
        .info-list {{
            margin: 0;
            padding-left: 18px;
            font-size: 13.5px;
            line-height: 1.65;
            color: {INK_MUTED};
        }}
        .info-list code {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 12px;
            background: {BG_CANVAS};
            border: 1px solid {BORDER};
            color: {INK};
            padding: 1px 5px;
            border-radius: 4px;
        }}

        /* Download & Action Buttons with SVG Download Icon */
        .stDownloadButton > button {{
            background-color: {NAVY_SB} !important;
            color: #FFFFFF !important;
            border: 1px solid {NAVY_SB} !important;
            border-radius: 8px !important;
            font-size: 13px !important;
            font-weight: 600 !important;
            padding: 8px 16px !important;
            gap: 7px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.08) !important;
        }}
        .stDownloadButton > button:hover {{
            background-color: {OCEAN} !important;
            border-color: {OCEAN} !important;
        }}
        .stDownloadButton > button::before {{
            content: "";
            display: inline-block;
            width: 15px;
            height: 15px;
            background-color: #FFFFFF;
            -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4'/%3E%3Cpolyline points='7 10 12 15 17 10'/%3E%3Cline x1='12' x2='12' y1='15' y2='3'/%3E%3C/svg%3E");
            mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4'/%3E%3Cpolyline points='7 10 12 15 17 10'/%3E%3Cline x1='12' x2='12' y1='15' y2='3'/%3E%3C/svg%3E");
            -webkit-mask-size: contain;
            mask-size: contain;
            -webkit-mask-repeat: no-repeat;
            mask-repeat: no-repeat;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner="Memuat model ResNet18 + SVM–SVR...")
def get_cached_models():
    return load_models(OUTPUT_DIR)


@st.cache_data(show_spinner=False)
def get_cached_samples() -> list[dict[str, Any]]:
    return list_sample_test_images(DATASET_DIR)


@st.cache_data(show_spinner=False)
def get_eval_csvs() -> dict[str, pd.DataFrame]:
    return {
        "eval_test": pd.read_csv(OUTPUT_DIR / "evaluasi_test.csv"),
        "roi_metrics": pd.read_csv(OUTPUT_DIR / "metrik_klasifikasi_roi_test.csv"),
        "anova": pd.read_csv(OUTPUT_DIR / "anova_19_fitur_test.csv"),
        "tahap1": pd.read_csv(OUTPUT_DIR / "tahap1_clahe_kernel_valid.csv"),
    }


def _pil_to_png_bytes(arr_rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr_rgb).save(buf, format="PNG")
    return buf.getvalue()


def _render_kpi_card(
    col,
    label: str,
    value: str,
    sub: str,
    icon_svg: str,
    accent: str = OCEAN,
    soft: str = OCEAN_SOFT,
    highlight_val: bool = False,
) -> None:
    cls = "kpi-card ocean" if highlight_val else "kpi-card"
    col.markdown(
        f"""
        <div class="{cls}" style="--kpi-accent:{accent};--kpi-soft:{soft};">
            <div class="kpi-top">
                <span class="kpi-lbl">{label}</span>
                <span class="kpi-icon">{icon_svg}</span>
            </div>
            <div class="kpi-val">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_header() -> None:
    st.markdown(
        f"""
        <div class="app-header">
            <div class="app-header-left">
                <div class="app-emblem">{ICON_FISH}</div>
                <div>
                    <div class="app-eyebrow">EEA65058 · PENGOLAHAN CITRA DIGITAL · UHO</div>
                    <h1 class="app-title">Penghitungan Otomatis Benih Ikan</h1>
                    <p class="app-subtitle">
                        CLAHE CIELAB (L*) · Segmentasi ΔE &amp; Watershed Selektif · Fusi 87-Dim (19 Ciri + ResNet18) · SVM–SVR
                    </p>
                </div>
            </div>
            <div class="status-chip">
                <span class="status-dot"></span>
                <span>Pipeline Aktif · SVM-RBF + SVR 3+</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_section_header(title: str, icon_svg: str = "", desc: str = "", right_html: str = "") -> None:
    icon_block = f'<span class="sec-icon">{icon_svg}</span>' if icon_svg else ""
    right = right_html if right_html else f'<span class="sec-desc">{desc}</span>'
    st.markdown(
        f"""
        <div class="sec-head">
            <div class="sec-title-wrap">{icon_block}<span class="sec-title">{title}</span></div>
            {right}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_tab_inference(
    pil_input: Image.Image | None,
    gt_count: int | None,
    source_name: str,
    margin_crop_pct: int,
) -> None:
    if pil_input is None:
        st.info("Pilih contoh citra uji, unggah foto wadah benih ikan, atau ambil foto lewat kamera di panel kiri.")
        return

    bundle, cnn_model = get_cached_models()

    inspect_idx = int(st.session_state.get("inspect_fish_pos", 0))
    res = run_inference(
        pil_input,
        bundle,
        cnn_model,
        margin_crop_pct=margin_crop_pct,
        inspect_fish_idx=inspect_idx,
    )

    c1, c2, c3, c4 = st.columns(4, gap="small")
    c_counts = res["class_counts"]
    _render_kpi_card(
        c1,
        "Total Benih Terhitung",
        f"{res['total_ikan']} Ekor",
        f"Kelas 1: {c_counts[1]} · Kelas 2: {c_counts[2]} · 3+: {c_counts[3]}",
        ICON_TARGET,
        accent=OCEAN,
        soft=OCEAN_SOFT,
        highlight_val=True,
    )
    _render_kpi_card(
        c2,
        "Total Kandidat ROI",
        f"{res['total_rois']}",
        f"ROI Benih Aktif: {sum(c_counts[1:])}",
        ICON_LAYERS,
        accent=TEAL,
        soft=TEAL_SOFT,
    )
    _render_kpi_card(
        c3,
        "Noise Dibuang (Kelas 0)",
        f"{c_counts[0]}",
        "Riak air &amp; pantulan wadah",
        ICON_FILTER,
        accent=AMBER,
        soft=AMBER_SOFT,
    )
    _render_kpi_card(
        c4,
        "Waktu Inferensi",
        f"{res['elapsed_ms']:.0f} ms",
        f"Sumber: {source_name}",
        ICON_CLOCK,
        accent=INDIGO,
        soft=INDIGO_SOFT,
    )

    if gt_count is not None:
        diff = res["total_ikan"] - gt_count
        sign = "+" if diff > 0 else ""
        if diff == 0:
            bar_cls, status_lbl, icon_svg = "exact", "Exact Match (Ground Truth Terverifikasi)", ICON_CHECK
        elif abs(diff) <= 1:
            bar_cls, status_lbl, icon_svg = "close", "Within-1 (Toleransi ±1 Ekor)", ICON_CHECK
        else:
            bar_cls, status_lbl, icon_svg = "warn", "Verifikasi Label Uji (Ground Truth)", ICON_INFO

        st.markdown(
            f"""
            <div class="gt-bar {bar_cls}">
                <div class="gt-bar-left">{icon_svg}<span>{status_lbl}</span></div>
                <div class="gt-pills">
                    <span class="gt-pill">Asli: {gt_count} ekor</span>
                    <span class="gt-pill">Prediksi: {res['total_ikan']} ekor</span>
                    <span class="gt-pill">Selisih: {sign}{diff} ekor</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    legend_html = (
        '<div class="legend-row">'
        '<span class="legend-item"><span class="dot" style="background:#22C55E;"></span>Kelas 1</span>'
        '<span class="legend-item"><span class="dot" style="background:#F59E0B;"></span>Kelas 2</span>'
        '<span class="legend-item"><span class="dot" style="background:#3B82F6;"></span>Klaster 3+</span>'
        "</div>"
    )
    _render_section_header("Hasil Deteksi & Penghitungan", icon_svg=ICON_SCAN, right_html=legend_html)

    col_in, col_out = st.columns(2, gap="medium")
    with col_in:
        with st.container(border=True):
            st.markdown(
                f"""
                <div class="panel-hdr">
                    <span class="panel-title">Citra Input (Normalisasi)</span>
                    <span class="panel-meta">{source_name}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.image(res["input_rgb"], use_container_width=True)
    with col_out:
        with st.container(border=True):
            st.markdown(
                f"""
                <div class="panel-hdr">
                    <span class="panel-title">Hasil Prediksi SVM–SVR</span>
                    <span class="panel-meta">{res['total_ikan']} Ekor Terdeteksi</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.image(res["vis_pred"], use_container_width=True)

    dl1, dl2, _ = st.columns([1.2, 1.2, 3.0])
    with dl1:
        st.download_button(
            "Unduh Gambar Hasil (.png)",
            data=_pil_to_png_bytes(res["vis_pred"]),
            file_name="hasil_deteksi_benih_ikan.png",
            mime="image/png",
            use_container_width=True,
        )
    if res["roi_records"]:
        df_roi = pd.DataFrame(res["roi_records"])
        with dl2:
            st.download_button(
                "Unduh Data ROI (.csv)",
                data=df_roi.to_csv(index=False).encode("utf-8"),
                file_name="rincian_roi_benih_ikan.csv",
                mime="text/csv",
                use_container_width=True,
            )

    _render_section_header(
        "Visualisasi Alur 4 Tahap Model",
        icon_svg=ICON_LAYERS,
        desc="Inspeksi bertahap dari praproses kanal L* hingga klasifikasi akhir",
    )

    fish_opts = res["fish_roi_options"]
    if fish_opts:
        sel_col, _ = st.columns([1.6, 3.4])
        with sel_col:
            selected_roi = st.selectbox(
                "Inspeksi Ciri ROI (Tahap 3)",
                options=list(range(len(fish_opts))),
                format_func=lambda idx: f"ROI #{fish_opts[idx]}",
                key="inspect_fish_pos",
            )
        if selected_roi != inspect_idx:
            res = run_inference(
                pil_input,
                bundle,
                cnn_model,
                margin_crop_pct=margin_crop_pct,
                inspect_fish_idx=int(selected_roi),
            )

    s1, s2, s3, s4 = st.columns(4, gap="small")
    stages = [
        (s1, "01", "Praproses (L*)", "CLAHE (1,5) + Median 5×5", res["vis_praproses"]),
        (s2, "02", "Segmentasi Biner", "Adaptive + ΔE + Watershed", res["vis_mask"]),
        (
            s3,
            "03",
            "Ekstraksi Ciri ROI",
            f"ROI #{res['inspected_roi_num']}: Patch · Skeleton · GLCM",
            res["vis_mosaic"],
        ),
        (s4, "04", "Klasifikasi SVM–SVR", f"Total {res['total_ikan']} Ekor (Noise dibuang)", res["vis_pred"]),
    ]
    for col_obj, num, title, sub, img_arr in stages:
        with col_obj:
            with st.container(border=True):
                st.markdown(
                    f"""
                    <div class="panel-hdr">
                        <span class="panel-title">{title}</span>
                        <span class="step-badge">{num}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if img_arr is not None:
                    st.image(img_arr, caption=sub, use_container_width=True)
                else:
                    st.info("Tidak ada ROI terdeteksi.")

    if res["roi_records"]:
        with st.expander("Lihat Tabel Rincian Ciri & Prediksi per ROI"):
            st.dataframe(pd.DataFrame(res["roi_records"]), use_container_width=True, hide_index=True)


def _render_tab_evaluation() -> None:
    dfs = get_eval_csvs()
    df_eval = dfs["eval_test"]
    df_roi = dfs["roi_metrics"]
    df_anova = dfs["anova"]
    df_tahap1 = dfs["tahap1"]

    k1, k2, k3, k4 = st.columns(4, gap="small")
    _render_kpi_card(
        k1,
        "Akurasi ROI (Test)",
        "89,34%",
        "8.386 ROI Uji · Macro F1 71,34%",
        ICON_TARGET,
        accent=TEAL,
        soft=TEAL_SOFT,
    )
    _render_kpi_card(
        k2,
        "MAE Hitung Ekor",
        "3,092",
        "95% CI: 2,524–3,745 ekor",
        ICON_FISH,
        accent=OCEAN,
        soft=OCEAN_SOFT,
        highlight_val=True,
    )
    _render_kpi_card(
        k3,
        "Akurasi Within-1",
        "64,29%",
        "Exact Match: 35,71% (294 Citra)",
        ICON_CHECK,
        accent=INDIGO,
        soft=INDIGO_SOFT,
    )
    _render_kpi_card(
        k4,
        "Cakupan Watershed",
        "94,83%",
        "Dataset: 1.717 Citra · 21.616 GT",
        ICON_LAYERS,
        accent=AMBER,
        soft=AMBER_SOFT,
    )

    _render_section_header(
        "Analisis Kinerja Model (Set Uji)",
        icon_svg=ICON_TARGET,
        desc="Evaluasi kesalahan hitung per kepadatan dan signifikansi 19 ciri klasik",
    )

    ch1, ch2 = st.columns(2, gap="medium")
    with ch1:
        with st.container(border=True):
            st.markdown(
                """
                <div class="panel-hdr">
                    <span class="panel-title">MAE per Tingkat Kepadatan</span>
                    <span class="panel-meta">Set Uji (N = 294)</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            df_dens = df_eval[df_eval["Kategori"] != "ALL_TEST"].copy()
            fig, ax = plt.subplots(figsize=(5.4, 3.4), dpi=160)
            fig.patch.set_facecolor(SURFACE)
            ax.set_facecolor(SURFACE)
            bar_cols = ["#94A3B8", "#38BDF8", OCEAN, NAVY_SB]
            bars = ax.bar(df_dens["Kategori"], df_dens["MAE"], color=bar_cols[: len(df_dens)], width=0.5)
            for b_bar in bars:
                val = b_bar.get_height()
                ax.text(
                    b_bar.get_x() + b_bar.get_width() / 2.0,
                    val + 0.14,
                    f"{val:.3f}".replace(".", ","),
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    fontweight="600",
                    color=INK,
                )
            ax.set_ylim(0, max(df_dens["MAE"]) * 1.22)
            ax.set_ylabel("MAE (ekor/citra)", fontsize=9, color=INK_MUTED)
            ax.yaxis.grid(True, linestyle="--", linewidth=0.6, color=BORDER, alpha=0.8)
            ax.set_axisbelow(True)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_color(BORDER_STRONG)
            ax.spines["bottom"].set_color(BORDER_STRONG)
            ax.tick_params(colors=INK_MUTED, labelsize=8.5)
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

    with ch2:
        with st.container(border=True):
            st.markdown(
                """
                <div class="panel-hdr">
                    <span class="panel-title">Top 8 Fitur Pembeda (ANOVA F-Score)</span>
                    <span class="panel-meta">p &lt; 0,000001</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            top8 = df_anova.head(8).iloc[::-1]
            fig2, ax2 = plt.subplots(figsize=(5.4, 3.4), dpi=160)
            fig2.patch.set_facecolor(SURFACE)
            ax2.set_facecolor(SURFACE)
            cols2 = [OCEAN if i >= len(top8) - 2 else TEAL for i in range(len(top8))]
            bars2 = ax2.barh(top8["Fitur"], top8["ANOVA_F"], color=cols2, height=0.58)
            for b_bar in bars2:
                w_val = b_bar.get_width()
                ax2.text(
                    w_val + 35,
                    b_bar.get_y() + b_bar.get_height() / 2.0,
                    f"{w_val:.0f}",
                    va="center",
                    fontsize=8.5,
                    fontweight="600",
                    color=INK,
                )
            ax2.set_xlim(0, max(top8["ANOVA_F"]) * 1.18)
            ax2.set_xlabel("ANOVA F-Score", fontsize=9, color=INK_MUTED)
            ax2.xaxis.grid(True, linestyle="--", linewidth=0.6, color=BORDER, alpha=0.8)
            ax2.set_axisbelow(True)
            ax2.spines["top"].set_visible(False)
            ax2.spines["right"].set_visible(False)
            ax2.spines["left"].set_color(BORDER_STRONG)
            ax2.spines["bottom"].set_color(BORDER_STRONG)
            ax2.tick_params(colors=INK_MUTED, labelsize=8.5)
            plt.tight_layout()
            st.pyplot(fig2, use_container_width=True)
            plt.close(fig2)

    _render_section_header(
        "Tabel Evaluasi Rinci",
        icon_svg=ICON_LAYERS,
        desc="Metrik per kelas ROI dan ablasi filter tahap praproses",
    )
    t1, t2 = st.columns(2, gap="medium")
    with t1:
        with st.container(border=True):
            st.markdown(
                """
                <div class="panel-hdr">
                    <span class="panel-title">Metrik Klasifikasi ROI per Kelas</span>
                    <span class="panel-meta">test/ · 8.386 ROI</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.dataframe(df_roi, use_container_width=True, hide_index=True)
    with t2:
        with st.container(border=True):
            st.markdown(
                """
                <div class="panel-hdr">
                    <span class="panel-title">Perbandingan Filter Tahap 1</span>
                    <span class="panel-meta">valid/ · N = 316</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.dataframe(df_tahap1, use_container_width=True, hide_index=True)


def _render_tab_about() -> None:
    _render_section_header(
        "Arsitektur Pipeline 4 Tahap",
        icon_svg=ICON_CPU,
        desc="Kombinasi pengolahan citra klasik (CIELAB + Watershed + GLCM) dan deep learning (ResNet18)",
    )
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        st.markdown(
            f"""
            <div class="info-card">
                <div class="info-card-hdr">{ICON_LAYERS}<span>1–2. Praproses &amp; Segmentasi</span></div>
                <ul class="info-list">
                    <li><strong>Praproses:</strong> Konversi ke ruang warna <strong>CIELAB</strong>, peningkatan kontras lokal kanal <code>L*</code> via <strong>CLAHE</strong> (<code>clipLimit=1.5</code>, <code>8×8</code>), dan reduksi pantulan lampu memakai <strong>Median Filter 5×5</strong>.</li>
                    <li><strong>Segmentasi:</strong> Gabungan <em>Adaptive Threshold</em> lokal + jarak warna <code>ΔE CIELAB</code>, dibersihkan dengan <em>Opening/Closing 3×3</em>, lalu pemecahan benih bersentuhan memakai <strong>Watershed Selektif</strong>.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="info-card teal">
                <div class="info-card-hdr">{ICON_CPU}<span>3–4. Fusi Ciri 87-Dim &amp; Klasifikasi</span></div>
                <ul class="info-list">
                    <li><strong>Ekstraksi Ciri:</strong> Menggabungkan <strong>19 ciri klasik</strong> (geometri, <em>skeletonization</em>, <em>convexity defects</em>, tekstur <strong>GLCM</strong> 4 orientasi) dengan <strong>64 dimensi PCA embedding ResNet18</strong> + <strong>4 probabilitas softmax CNN</strong>.</li>
                    <li><strong>Prediksi:</strong> <strong>SVM (RBF, C=5)</strong> menyaring <em>noise</em> (<code>0</code>) dan mengklasifikasikan ROI (<code>1, 2, 3+</code>), dilengkapi kalibrasi kontinu <strong>SVR</strong> pada klaster <code>3+</code>.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    _render_section_header("Tim Pengembang & Pengampu", icon_svg=ICON_USERS)
    st.markdown(
        f"""
        <div class="info-card">
            <div class="info-card-hdr">{ICON_USERS}<span>Program Studi Teknik Informatika · Universitas Halu Oleo (Kendari)</span></div>
            <ul class="info-list">
                <li><strong>Anggota Kelompok:</strong> Anissa Salsabila · La Ode Muhamad Dirga (<code>E1E124007</code>) · Putu Eka Febriani</li>
                <li><strong>Mata Kuliah:</strong> Pengolahan Citra Digital (<code>EEA65058</code>)</li>
                <li><strong>Dosen Pengampu:</strong> Rizal Adi Saputra, S.T., M.Kom</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    _inject_design_css()
    _render_header()

    samples = get_cached_samples()

    with st.sidebar:
        st.markdown(
            f"""
            <div class="sb-brand">
                <div class="sb-brand-icon">{ICON_FISH}</div>
                <div>
                    <div class="sb-brand-title">FishFry Counter</div>
                    <div class="sb-brand-sub">PCD · UHO v1.0</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(f'<div class="sb-sec-hdr">{ICON_IMAGE}<span>Sumber Input</span></div>', unsafe_allow_html=True)
        mode = st.radio(
            "Sumber Citra",
            ["Contoh Dataset Uji", "Upload Citra Baru", "Ambil Foto Kamera"],
            index=0,
            label_visibility="collapsed",
        )

        st.markdown(f'<div class="sb-sec-hdr">{ICON_SLIDERS}<span>Praproses Wadah</span></div>', unsafe_allow_html=True)
        margin_crop = st.slider(
            "Potong Tepi Wadah (%)",
            min_value=0,
            max_value=20,
            value=0,
            step=2,
            help="Gunakan bila foto baru memiliki pinggiran meja atau baki yang terlalu mencolok.",
        )

        pil_input: Image.Image | None = None
        gt_count: int | None = None
        source_name = "-"

        if mode == "Contoh Dataset Uji":
            if samples:
                st.markdown(
                    f'<div class="sb-sec-hdr">{ICON_SCAN}<span>Sampel Dataset (test/)</span></div>',
                    unsafe_allow_html=True,
                )
                chosen = st.selectbox(
                    "Pilih Citra Uji",
                    options=samples,
                    format_func=lambda item: item["label"],
                    label_visibility="collapsed",
                )
                pil_input = Image.open(chosen["path"])
                gt_count = chosen["gt"]
                source_name = chosen["path"].name
            else:
                st.warning("Folder dataset/test/images tidak ditemukan.")
        elif mode == "Upload Citra Baru":
            st.markdown(f'<div class="sb-sec-hdr">{ICON_IMAGE}<span>Unggah Berkas</span></div>', unsafe_allow_html=True)
            up = st.file_uploader(
                "Unggah Foto Wadah Benih",
                type=["jpg", "jpeg", "png", "webp"],
                label_visibility="collapsed",
            )
            if up is not None:
                pil_input = Image.open(up)
                source_name = up.name
        else:
            st.markdown(f'<div class="sb-sec-hdr">{ICON_SCAN}<span>Kamera Langsung</span></div>', unsafe_allow_html=True)
            cam = st.camera_input("Arahkan Kamera ke Wadah Benih", label_visibility="collapsed")
            if cam is not None:
                pil_input = Image.open(cam)
                source_name = "Kamera Langsung"

        st.markdown(
            """
            <div class="sb-arch-card">
                <div class="sb-arch-title">Arsitektur Model</div>
                <div class="sb-arch-sub">Fusi 87-Dimensi + Kalibrasi 3+</div>
                <div class="sb-tag-row">
                    <span class="sb-tag">CIELAB</span>
                    <span class="sb-tag">Watershed</span>
                    <span class="sb-tag">GLCM</span>
                    <span class="sb-tag">ResNet18</span>
                    <span class="sb-tag">SVM-RBF</span>
                    <span class="sb-tag">SVR</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    tab1, tab2, tab3 = st.tabs(
        ["Hitung & Alur 4 Tahap", "Evaluasi & Dataset", "Metode & Tim"]
    )
    with tab1:
        _render_tab_inference(pil_input, gt_count, source_name, margin_crop)
    with tab2:
        _render_tab_evaluation()
    with tab3:
        _render_tab_about()


if __name__ == "__main__":
    main()
