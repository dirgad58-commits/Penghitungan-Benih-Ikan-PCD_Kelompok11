"""Aplikasi Web Penghitungan Otomatis Benih Ikan — Selaras Palet & Hierarki Poster PCD UHO."""

from __future__ import annotations

import base64
import io
import pathlib
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from core.pipeline import (
    list_dataset_images,
    list_sample_test_images,
    load_models,
    run_inference,
)

BASE_DIR = pathlib.Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output"
DATASET_DIR = BASE_DIR / "dataset"
ASSETS_DIR = BASE_DIR / "poster_assets"

# Exact Poster Color System
NAVY = "#0A2D52"
NAVY_MID = "#0E3E6E"
NAVY_LIGHT = "#12487A"
OCEAN = "#15659B"
SKY_ACCENT = "#2694D4"
AMBER = "#F59E0B"
BG_ICE = "#EAF4FA"
SURFACE = "#FFFFFF"
BORDER = "#D3E3F0"
BORDER_STRONG = "#B6CEE3"
INK = "#0A2D52"
INK_MUTED = "#2B4C6F"
INK_SUBTLE = "#587694"
EMERALD = "#059669"

# Custom SVG Page Icon (no emoji)
PAGE_ICON_SVG = (
    "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E"
    "%3Crect width='32' height='32' rx='8' fill='%230B2C4D'/%3E"
    "%3Cpath d='M8 16c1.5-4 6-6.5 10-6.5s7 2.5 8 6.5c-1 4-4 6.5-8 6.5S9.5 20 8 16Z' "
    "fill='none' stroke='%23F5A623' stroke-width='2'/%3E"
    "%3Ccircle cx='21' cy='15' r='1.3' fill='%23F5A623'/%3E"
    "%3Cpath d='M8 13.5L5 11v10l3-2.5' fill='none' stroke='%23F5A623' stroke-width='2' "
    "stroke-linecap='round' stroke-linejoin='round'/%3E%3C/svg%3E"
)

# Monoline SVG Icons
ICON_FISH = (
    '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M6.5 12c.94-3.46 4.94-6 8.5-6 3.56 0 6.06 2.54 7 6-.94 3.47-3.44 6-7 6s-7.56-2.53-8.5-6Z"/>'
    '<path d="M18 12v.5"/><path d="M16 17.93a9.77 9.77 0 0 1 0-11.86"/>'
    '<path d="M7 10.67C7 8 5.58 5.97 2.73 5.5c-1 1.5-1 5 .23 6.5-1.24 1.5-1.24 5-.23 6.5C5.58 18.03 7 16 7 13.33"/>'
    "</svg>"
)
ICON_SCAN = (
    '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M3 7V5a2 2 0 0 1 2-2h2"/><path d="M17 3h2a2 2 0 0 1 2 2v2"/>'
    '<path d="M21 17v2a2 2 0 0 1-2 2h-2"/><path d="M7 21H5a2 2 0 0 1-2-2v-2"/>'
    '<circle cx="12" cy="12" r="3"/>'
    "</svg>"
)
ICON_IMAGE = (
    '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
    '<rect width="18" height="18" x="3" y="3" rx="2" ry="2"/><circle cx="9" cy="9" r="2"/>'
    '<path d="m21 15-3.086-3.086a2 2 0 0 0-2.828 0L6 21"/>'
    "</svg>"
)
ICON_SLIDERS = (
    '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
    '<line x1="4" x2="4" y1="21" y2="14"/><line x1="4" x2="4" y1="10" y2="3"/>'
    '<line x1="12" x2="12" y1="21" y2="12"/><line x1="12" x2="12" y1="8" y2="3"/>'
    '<line x1="20" x2="20" y1="21" y2="16"/><line x1="20" x2="20" y1="12" y2="3"/>'
    '<line x1="2" x2="6" y1="14" y2="14"/><line x1="10" x2="14" y1="8" y2="8"/>'
    '<line x1="18" x2="22" y1="16" y2="16"/>'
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
ICON_LAYERS = (
    '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="m12.83 2.18a2 2 0 0 0-1.66 0L2.6 6.08a1 1 0 0 0 0 1.83l8.58 3.91a2 2 0 0 0 1.66 0l8.58-3.9a1 1 0 0 0 0-1.83Z"/>'
    '<path d="m22 17.65-9.17 4.16a2 2 0 0 1-1.66 0L2 17.65"/>'
    '<path d="m22 12.65-9.17 4.16a2 2 0 0 1-1.66 0L2 12.65"/>'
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


st.set_page_config(
    page_title="Penghitungan Benih Ikan · PCD UHO",
    page_icon=PAGE_ICON_SVG,
    layout="wide",
    initial_sidebar_state="expanded",
)


def _inject_webapp_css() -> None:
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

        html, body, [class*="css"] {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
            -webkit-font-smoothing: antialiased;
        }}
        .stApp {{
            background-color: {BG_ICE};
            color: {INK};
        }}

        /* Poster-Matched Ocean Navy Sidebar */
        section[data-testid="stSidebar"] {{
            background: linear-gradient(180deg, {NAVY} 0%, {NAVY_MID} 58%, {NAVY_LIGHT} 100%);
            border-right: 1px solid rgba(255, 255, 255, 0.12);
        }}
        section[data-testid="stSidebar"] .block-container {{
            padding-top: 1.2rem !important;
        }}
        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] label,
        section[data-testid="stSidebar"] span {{
            color: #EEF6FC !important;
        }}
        section[data-testid="stSidebar"] [data-baseweb="select"] > div {{
            background-color: rgba(8, 30, 56, 0.72) !important;
            border: 1px solid rgba(125, 211, 252, 0.28) !important;
            border-radius: 8px !important;
        }}
        section[data-testid="stSidebar"] [data-baseweb="select"] span {{
            color: #FFFFFF !important;
            font-size: 13px !important;
        }}
        section[data-testid="stSidebar"] [data-baseweb="select"] svg {{
            fill: #BFD7ED !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stFileUploader"] section {{
            background-color: rgba(8, 30, 56, 0.55);
            border: 1.5px dashed {AMBER};
            border-radius: 10px;
        }}
        section[data-testid="stSidebar"] [data-testid="stFileUploader"] button {{
            background-color: {AMBER} !important;
            color: {NAVY} !important;
            font-weight: 700 !important;
            border: none !important;
            border-radius: 6px !important;
        }}
        section[data-testid="stSidebar"] [data-baseweb="slider"] div[role="slider"] {{
            background-color: {AMBER} !important;
            border-color: #FFFFFF !important;
        }}
        header[data-testid="stHeader"] {{
            background: transparent !important;
            height: 2.2rem;
        }}
        #MainMenu, footer {{
            visibility: hidden;
        }}
        .block-container {{
            padding-top: 1.5rem !important;
            padding-bottom: 2.5rem !important;
            max-width: 1380px;
        }}

        /* Hero Banner (Poster-Matched: Ocean Photo + Deep Navy Overlay + Amber Wave + Tray Visual) */
        .hero-section {{
            position: relative;
            overflow: hidden;
            border-radius: 16px;
            padding: 26px 32px;
            min-height: 185px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 24px;
            margin-bottom: 16px;
            border-bottom: 4px solid {AMBER};
            box-shadow: 0 10px 26px rgba(10, 45, 82, 0.18);
            background-color: {NAVY};
            background-size: cover;
            background-position: center;
        }}
        .hero-left {{
            position: relative;
            z-index: 2;
            max-width: 68%;
        }}
        .hero-eyebrow {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 11.5px;
            font-weight: 600;
            letter-spacing: 0.06em;
            color: #D8ECFA;
            margin-bottom: 6px;
        }}
        .hero-eyebrow span {{
            color: {AMBER};
        }}
        .hero-title {{
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 29px;
            font-weight: 800;
            line-height: 1.15;
            letter-spacing: -0.02em;
            color: #FFFFFF;
            margin: 0 0 8px 0;
        }}
        .hero-title .amber {{
            color: {AMBER};
        }}
        .hero-sub {{
            font-size: 13px;
            line-height: 1.5;
            color: #D8ECFA;
            margin: 0 0 12px 0;
        }}
        .hero-status {{
            display: inline-flex;
            align-items: center;
            gap: 8px;
            background: rgba(255, 255, 255, 0.10);
            border: 1px solid rgba(255, 255, 255, 0.20);
            border-radius: 999px;
            padding: 5px 13px;
            font-size: 12px;
            font-weight: 500;
            color: #F0F7FC;
        }}
        .nav-dot {{
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background: #34D399;
        }}
        .hero-right {{
            position: relative;
            z-index: 2;
            display: flex;
            align-items: flex-end;
            justify-content: flex-end;
            gap: 8px;
            flex-shrink: 0;
        }}
        .hero-tray-img {{
            max-height: 172px;
            width: auto;
            object-fit: contain;
            filter: drop-shadow(0 12px 24px rgba(4, 18, 36, 0.52));
        }}
        .hero-wave {{
            position: absolute;
            right: -10px;
            bottom: -2px;
            width: 46%;
            height: 62px;
            z-index: 1;
            pointer-events: none;
            opacity: 0.92;
        }}

        /* Top-Level Page Tabs: Open Fluid Underline Bar (Not Boxy) */
        .stTabs [data-baseweb="tab-list"] {{
            gap: 24px;
            background: transparent;
            border-bottom: 1.5px solid {BORDER};
            border-radius: 0;
            padding: 0 4px;
            margin-bottom: 18px;
            width: 100%;
        }}
        .stTabs [data-baseweb="tab"] {{
            height: 40px;
            background: transparent !important;
            border: none !important;
            border-bottom: 2.5px solid transparent !important;
            border-radius: 0 !important;
            padding: 8px 2px !important;
            font-size: 13.5px !important;
            font-weight: 600 !important;
            color: {INK_SUBTLE} !important;
            gap: 7px;
        }}
        .stTabs [data-baseweb="tab"]:hover {{
            background: transparent !important;
            color: {NAVY} !important;
        }}
        .stTabs [aria-selected="true"] {{
            background: transparent !important;
            color: {NAVY} !important;
            border-bottom: 2.5px solid {AMBER} !important;
        }}
        .stTabs [data-baseweb="tab-highlight"],
        .stTabs [data-baseweb="tab-border"] {{
            display: none !important;
        }}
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

        /* Universal White Surface Containers (Contrast-Safe across all Streamlit versions) */
        div[data-testid="stVerticalBlockBorderWrapper"] {{
            background-color: {SURFACE} !important;
            border: 1px solid {BORDER} !important;
            border-radius: 14px !important;
            box-shadow: 0 1px 4px rgba(11, 44, 77, 0.04);
        }}

        /* Sidebar Control Header Block */
        .ctrl-banner {{
            background: rgba(255, 255, 255, 0.10);
            border: 1px solid rgba(255, 255, 255, 0.16);
            border-radius: 10px;
            padding: 11px 14px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 12px;
        }}
        .ctrl-title {{
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 14.5px;
            font-weight: 700;
            color: #FFFFFF;
        }}
        .ctrl-pill {{
            background: {AMBER};
            color: {NAVY};
            font-size: 10.5px;
            font-weight: 800;
            letter-spacing: 0.05em;
            padding: 3px 9px;
            border-radius: 999px;
            text-transform: uppercase;
        }}
        .ctrl-sec-lbl {{
            display: flex;
            align-items: center;
            gap: 6px;
            font-size: 11px;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #BFD7ED;
            margin: 14px 0 6px 0;
        }}
        .ctrl-sec-lbl svg {{
            color: {AMBER};
        }}
        .ctrl-arch {{
            background: rgba(8, 30, 56, 0.55);
            border: 1px solid rgba(255, 255, 255, 0.14);
            border-radius: 10px;
            padding: 12px 13px;
            margin-top: 16px;
        }}
        .ctrl-arch-title {{
            font-size: 12px;
            font-weight: 700;
            color: #FFFFFF;
        }}
        .ctrl-arch-desc {{
            font-size: 11.5px;
            color: #D2E4F5;
            margin-top: 3px;
            line-height: 1.45;
        }}
        .ctrl-tags {{
            display: flex;
            flex-wrap: wrap;
            gap: 5px;
            margin-top: 8px;
        }}
        .ctrl-tag {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 10.5px;
            font-weight: 600;
            color: #FFFFFF;
            background: rgba(21, 101, 155, 0.55);
            border: 1px solid rgba(125, 211, 252, 0.25);
            border-radius: 5px;
            padding: 2px 7px;
        }}

        /* Segmented Control Switcher (replaces ugly radio circles for Mode Tampilan Kanvas) */
        div[role="radiogroup"][aria-label="Mode Tampilan Kanvas"] {{
            display: inline-flex !important;
            flex-direction: row !important;
            background: #E6EFF7;
            padding: 4px;
            border-radius: 10px;
            gap: 4px;
            width: fit-content;
            margin-bottom: 10px;
        }}
        div[role="radiogroup"][aria-label="Mode Tampilan Kanvas"] label {{
            background: transparent;
            padding: 7px 16px !important;
            border-radius: 7px !important;
            margin: 0 !important;
            cursor: pointer;
            transition: background 0.15s ease, color 0.15s ease;
        }}
        div[role="radiogroup"][aria-label="Mode Tampilan Kanvas"] label > div:first-child {{
            display: none !important;
        }}
        div[role="radiogroup"][aria-label="Mode Tampilan Kanvas"] label p {{
            font-size: 13px !important;
            font-weight: 600 !important;
            color: {INK_MUTED} !important;
            margin: 0 !important;
        }}
        div[role="radiogroup"][aria-label="Mode Tampilan Kanvas"] label:has(input:checked) {{
            background: {SURFACE} !important;
            box-shadow: 0 1px 3px rgba(11, 44, 77, 0.12);
        }}
        div[role="radiogroup"][aria-label="Mode Tampilan Kanvas"] label:has(input:checked) p {{
            color: {NAVY} !important;
        }}

        /* Right Canvas: Fluid Result Strip (soft elevation, no heavy boxiness) */
        .result-strip {{
            background: rgba(255, 255, 255, 0.86);
            backdrop-filter: blur(8px);
            border: none;
            border-radius: 16px;
            padding: 20px 26px;
            box-shadow: 0 4px 20px rgba(10, 45, 82, 0.05);
            margin-bottom: 16px;
        }}
        .result-top {{
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 18px;
        }}
        .result-hero {{
            display: flex;
            flex-direction: column;
            gap: 4px;
        }}
        .result-eyebrow {{
            display: inline-flex;
            align-items: center;
            gap: 6px;
            font-size: 11.5px;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: {OCEAN};
        }}
        .result-count-row {{
            display: flex;
            align-items: baseline;
            gap: 10px;
        }}
        .result-count {{
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-variant-numeric: tabular-nums;
            font-size: 40px;
            font-weight: 800;
            letter-spacing: -0.025em;
            color: {NAVY};
            line-height: 1.05;
        }}
        .result-unit-pill {{
            background: {AMBER};
            color: {NAVY};
            font-size: 12px;
            font-weight: 800;
            padding: 3px 10px;
            border-radius: 999px;
        }}
        .result-breakdown {{
            font-size: 12.5px;
            color: {INK_SUBTLE};
            font-variant-numeric: tabular-nums;
        }}
        .result-metrics {{
            display: flex;
            flex-wrap: wrap;
            gap: 24px;
            padding-left: 22px;
            border-left: 1px solid {BORDER};
        }}
        .rm-item {{
            display: flex;
            flex-direction: column;
            gap: 2px;
        }}
        .rm-lbl {{
            font-size: 11.5px;
            font-weight: 600;
            color: {INK_SUBTLE};
        }}
        .rm-val {{
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-variant-numeric: tabular-nums;
            font-size: 22px;
            font-weight: 700;
            color: {NAVY};
            line-height: 1.2;
        }}
        .rm-sub {{
            font-size: 11px;
            color: {INK_SUBTLE};
        }}

        /* Ground Truth Verification Strip */
        .gt-strip {{
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 10px;
            margin-top: 14px;
            padding-top: 12px;
            border-top: 1px solid {BORDER};
            font-size: 12.5px;
        }}
        .gt-status {{
            display: inline-flex;
            align-items: center;
            gap: 7px;
            font-weight: 600;
        }}
        .gt-status.exact {{ color: {EMERALD}; }}
        .gt-status.close {{ color: {OCEAN}; }}
        .gt-status.warn {{ color: #B45309; }}
        .gt-nums {{
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            font-family: 'JetBrains Mono', monospace;
            font-size: 11.5px;
            color: {INK_MUTED};
        }}
        .gt-chip {{
            background: {BG_ICE};
            border: 1px solid {BORDER};
            padding: 2px 9px;
            border-radius: 6px;
        }}

        /* Fluid Image Framing & Clean Headers (Less Boxy) */
        div[data-testid="stVerticalBlockBorderWrapper"] {{
            background-color: rgba(255, 255, 255, 0.78) !important;
            border: none !important;
            border-radius: 14px !important;
            box-shadow: 0 3px 14px rgba(10, 45, 82, 0.045);
        }}
        [data-testid="stImage"] img {{
            border-radius: 10px;
        }}
        .panel-hdr {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            min-height: 32px;
            padding-bottom: 6px;
            margin-bottom: 8px;
            border-bottom: 1px solid rgba(10, 45, 82, 0.07);
        }}
        .panel-title {{
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 13.5px;
            font-weight: 700;
            color: {NAVY};
        }}
        .panel-meta {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 11px;
            color: {INK_SUBTLE};
        }}
        .step-badge {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 11px;
            font-weight: 700;
            color: {NAVY};
            background: {AMBER};
            padding: 2px 8px;
            border-radius: 5px;
        }}
        .step-badge.blue {{
            color: #FFFFFF;
            background: {OCEAN};
        }}

        /* Legend Bar */
        .legend-bar {{
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 8px;
            margin: 4px 0 10px 0;
        }}
        .legend-row {{
            display: inline-flex;
            align-items: center;
            gap: 12px;
            background: {SURFACE};
            border: 1px solid {BORDER};
            padding: 4px 12px;
            border-radius: 999px;
            font-size: 11.5px;
            font-weight: 600;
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

        /* Evaluation & Info Cards */
        .eval-card {{
            background: {SURFACE};
            border: 1px solid {BORDER};
            border-radius: 12px;
            padding: 15px 18px;
            height: 100%;
            box-shadow: 0 1px 3px rgba(11, 44, 77, 0.03);
        }}
        .eval-lbl {{
            font-size: 12px;
            font-weight: 600;
            color: {INK_SUBTLE};
            margin-bottom: 6px;
        }}
        .eval-val {{
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-variant-numeric: tabular-nums;
            font-size: 28px;
            font-weight: 800;
            color: {NAVY};
            line-height: 1.1;
        }}
        .eval-val.highlight {{
            color: {OCEAN};
        }}
        .eval-sub {{
            font-size: 12px;
            color: {INK_SUBTLE};
            margin-top: 6px;
        }}
        .sec-head {{
            display: flex;
            align-items: center;
            gap: 8px;
            margin: 20px 0 10px 0;
        }}
        .sec-pill {{
            background: {AMBER};
            color: {NAVY};
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 12px;
            font-weight: 800;
            padding: 3px 11px;
            border-radius: 999px;
            text-transform: uppercase;
            letter-spacing: 0.03em;
        }}
        .sec-title {{
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 16px;
            font-weight: 700;
            color: {NAVY};
        }}
        .info-card {{
            background: {SURFACE};
            border: 1px solid {BORDER};
            border-radius: 12px;
            padding: 18px 20px;
            height: 100%;
        }}
        .info-card-hdr {{
            display: flex;
            align-items: center;
            gap: 8px;
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 14.5px;
            font-weight: 700;
            color: {NAVY};
            margin-bottom: 10px;
        }}
        .info-card-hdr svg {{
            color: {OCEAN};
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
            background: {BG_ICE};
            border: 1px solid {BORDER};
            color: {NAVY};
            padding: 1px 5px;
            border-radius: 4px;
        }}

        /* Download Buttons: Primary (Navy) vs Secondary (Outline) */
        .stDownloadButton > button {{
            height: 40px !important;
            border-radius: 8px !important;
            font-size: 13px !important;
            font-weight: 600 !important;
            padding: 8px 16px !important;
            gap: 7px;
        }}
        .stDownloadButton > button[kind="primary"] {{
            background-color: {NAVY} !important;
            color: #FFFFFF !important;
            border: 1px solid {NAVY} !important;
        }}
        .stDownloadButton > button[kind="primary"]:hover {{
            background-color: {OCEAN} !important;
            border-color: {OCEAN} !important;
        }}
        .stDownloadButton > button[kind="secondary"] {{
            background-color: {SURFACE} !important;
            color: {NAVY} !important;
            border: 1px solid {BORDER_STRONG} !important;
        }}
        .stDownloadButton > button[kind="secondary"]:hover {{
            background-color: {BG_ICE} !important;
            border-color: {OCEAN} !important;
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
def get_cached_dataset(split: str) -> list[dict[str, Any]]:
    return list_dataset_images(DATASET_DIR, split=split)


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


@st.cache_data(show_spinner=False)
def _load_asset_b64(filename: str) -> str:
    p = ASSETS_DIR / filename
    if not p.exists():
        return ""
    return base64.b64encode(p.read_bytes()).decode("ascii")


def _render_top_navbar() -> None:
    ocean_b64 = _load_asset_b64("ocean_bg.jpg")
    hero_b64 = _load_asset_b64("hero_tray_splash.png") or _load_asset_b64("tray_clean.png")

    bg_style = (
        f"background-image: linear-gradient(108deg, rgba(10,45,82,0.93) 0%, "
        f"rgba(15,76,129,0.85) 58%, rgba(21,101,155,0.78) 100%), "
        f"url('data:image/jpeg;base64,{ocean_b64}');"
        if ocean_b64
        else f"background: linear-gradient(115deg, {NAVY} 0%, {OCEAN} 100%);"
    )
    hero_visual = (
        f'<div class="hero-right"><img src="data:image/png;base64,{hero_b64}" class="hero-tray-img" alt="Wadah Benih Ikan"></div>'
        if hero_b64
        else ""
    )

    st.markdown(
        f"""
        <div class="hero-section" style="{bg_style}">
            <div class="hero-left">
                <div class="hero-eyebrow">IMPLEMENTASI FUSI <span>RESNET18</span>, GEOMETRI, &amp; GLCM · EEA65058 UHO</div>
                <div class="hero-title">PENGHITUNGAN OTOMATIS <span class="amber">BENIH IKAN</span></div>
                <p class="hero-sub">
                    Dalam Wadah Berbasis CLAHE CIELAB, Segmentasi Watershed Selektif, dan Klasifikasi Support Vector Machine (SVM–SVR)
                </p>
                <div class="hero-status">
                    <span class="nav-dot"></span>
                    <span>Pipeline Aktif · Akurasi ROI 89,34% · MAE 3,092 Ekor</span>
                </div>
            </div>
            {hero_visual}
            <svg class="hero-wave" viewBox="0 0 500 80" preserveAspectRatio="none">
                <path d="M0,80 C150,20 320,10 500,55 L500,80 Z" fill="{AMBER}" fill-opacity="0.22"/>
            </svg>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_workspace_tab(
    pil_input: Image.Image | None,
    gt_count: int | None,
    source_name: str,
    margin_crop: int,
    auto_drop_rim: bool,
) -> None:
    if pil_input is None:
        st.info("Pilih contoh citra uji, unggah foto wadah benih ikan, atau ambil foto lewat kamera di sidebar kiri.")
        return

    bundle, cnn_model = get_cached_models()
    if st.session_state.get("_last_source_name") != source_name:
        st.session_state["_last_source_name"] = source_name
        st.session_state["inspect_fish_pos"] = 0

    raw_inspect = st.session_state.get("inspect_fish_pos", 0)
    try:
        inspect_idx = int(raw_inspect) if raw_inspect is not None else 0
    except (TypeError, ValueError):
        inspect_idx = 0

    res = run_inference(
        pil_input,
        bundle,
        cnn_model,
        margin_crop_pct=margin_crop,
        inspect_fish_idx=inspect_idx,
        drop_rim=auto_drop_rim,
    )

    c_counts = res["class_counts"]
    gt_html = ""
    if gt_count is not None:
        diff = res["total_ikan"] - gt_count
        sign = "+" if diff > 0 else ""
        if diff == 0:
            gt_cls, gt_lbl, gt_icon = "exact", "Exact Match (Ground Truth Terverifikasi)", ICON_CHECK
        elif abs(diff) <= 1:
            gt_cls, gt_lbl, gt_icon = "close", "Within-1 (Toleransi ±1 Ekor)", ICON_CHECK
        else:
            gt_cls, gt_lbl, gt_icon = "warn", "Verifikasi Label Uji (Ground Truth)", ICON_INFO

        gt_html = (
            f'<div class="gt-strip">'
            f'<div class="gt-status {gt_cls}">{gt_icon}<span>{gt_lbl}</span></div>'
            f'<div class="gt-nums">'
            f'<span class="gt-chip">Asli: {gt_count} ekor</span>'
            f'<span class="gt-chip">Prediksi: {res["total_ikan"]} ekor</span>'
            f'<span class="gt-chip">Selisih: {sign}{diff} ekor</span>'
            f'</div></div>'
        )

    st.markdown(
        f"""
        <div class="result-strip">
            <div class="result-top">
                <div class="result-hero">
                    <div class="result-eyebrow">{ICON_SCAN}<span>Total Benih Terhitung</span></div>
                    <div class="result-count-row">
                        <span class="result-count">{res['total_ikan']}</span>
                        <span class="result-unit-pill">EKOR</span>
                    </div>
                    <div class="result-breakdown">
                        Kelas 1: <strong>{c_counts[1]}</strong> &nbsp;·&nbsp;
                        Kelas 2: <strong>{c_counts[2]}</strong> &nbsp;·&nbsp;
                        Klaster 3+: <strong>{c_counts[3]}</strong>
                    </div>
                </div>
                <div class="result-metrics">
                    <div class="rm-item">
                        <span class="rm-lbl">Kandidat ROI</span>
                        <span class="rm-val">{res['total_rois']}</span>
                        <span class="rm-sub">Aktif: {sum(c_counts[1:])}</span>
                    </div>
                    <div class="rm-item">
                        <span class="rm-lbl">Noise (Kelas 0)</span>
                        <span class="rm-val">{c_counts[0]}</span>
                        <span class="rm-sub">Riak / pantulan</span>
                    </div>
                    <div class="rm-item">
                        <span class="rm-lbl">Waktu Proses</span>
                        <span class="rm-val">{res['elapsed_ms']:.0f} ms</span>
                        <span class="rm-sub">{source_name}</span>
                    </div>
                </div>
            </div>
            {gt_html}
        </div>
        """,
        unsafe_allow_html=True,
    )

    view_mode = st.radio(
        "Mode Tampilan Kanvas",
        ["Deteksi & Perbandingan", "Alur 4 Tahap", "Tabel Data ROI"],
        horizontal=True,
        label_visibility="collapsed",
    )

    if view_mode == "Deteksi & Perbandingan":
        st.markdown(
            """
            <div class="legend-bar">
                <span style="font-size:12.5px;font-weight:600;color:#2B4C6F;">Perbandingan Citra Input vs Hasil Deteksi</span>
                <div class="legend-row">
                    <span class="legend-item"><span class="dot" style="background:#94A3B8;"></span>Kelas 0: Noise (dibuang)</span>
                    <span class="legend-item"><span class="dot" style="background:#50C800;"></span>Kelas 1</span>
                    <span class="legend-item"><span class="dot" style="background:#F5A623;"></span>Kelas 2</span>
                    <span class="legend-item"><span class="dot" style="background:#EB5A32;"></span>Klaster 3+</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        c_in, c_out = st.columns(2, gap="medium")
        with c_in:
            with st.container(border=True):
                st.markdown(
                    f'<div class="panel-hdr"><span class="panel-title">Citra Input</span><span class="panel-meta">{source_name}</span></div>',
                    unsafe_allow_html=True,
                )
                st.image(res["input_rgb"], use_container_width=True)
        with c_out:
            with st.container(border=True):
                st.markdown(
                    f'<div class="panel-hdr"><span class="panel-title">Hasil Prediksi SVM–SVR</span><span class="panel-meta">{res["total_ikan"]} Ekor</span></div>',
                    unsafe_allow_html=True,
                )
                st.image(res["vis_pred"], use_container_width=True)

        dl1, dl2, _ = st.columns([1.2, 1.2, 2.6])
        with dl1:
            st.download_button(
                "Unduh Gambar Hasil (.png)",
                data=_pil_to_png_bytes(res["vis_pred"]),
                file_name="hasil_deteksi_benih_ikan.png",
                mime="image/png",
                type="primary",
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
                    type="secondary",
                    use_container_width=True,
                )

    elif view_mode == "Alur 4 Tahap":
        fish_opts = res["fish_roi_options"]
        if fish_opts:
            if inspect_idx >= len(fish_opts) or inspect_idx < 0:
                st.session_state["inspect_fish_pos"] = 0
                inspect_idx = 0
            sel_col, _ = st.columns([1.6, 3.0])
            with sel_col:
                selected_roi = st.selectbox(
                    "Inspeksi Ciri ROI (Tahap 3):",
                    options=list(range(len(fish_opts))),
                    format_func=lambda idx: f"ROI #{fish_opts[idx]}",
                    key="inspect_fish_pos",
                )
            if selected_roi != inspect_idx:
                res = run_inference(
                    pil_input,
                    bundle,
                    cnn_model,
                    margin_crop_pct=margin_crop,
                    inspect_fish_idx=int(selected_roi),
                    drop_rim=auto_drop_rim,
                )

        s1, s2, s3, s4 = st.columns(4, gap="small")
        stages = [
            (s1, "01", True, "Praproses (L*)", "CLAHE (1,5) + Median 5×5", res["vis_praproses"]),
            (s2, "02", True, "Segmentasi Biner", "Adaptive + ΔE + Watershed", res["vis_mask"]),
            (
                s3,
                "03",
                False,
                "Ekstraksi Ciri ROI",
                f"ROI #{res['inspected_roi_num']}: Patch · Skeleton · Defek · GLCM",
                res["vis_mosaic"],
            ),
            (s4, "04", False, "Klasifikasi SVM–SVR", f"Noise dibuang · Total {res['total_ikan']} Ekor", res["vis_pred"]),
        ]
        for col_obj, num, is_blue, title, sub, img_arr in stages:
            badge_cls = "step-badge blue" if is_blue else "step-badge"
            with col_obj:
                with st.container(border=True):
                    st.markdown(
                        f'<div class="panel-hdr"><span class="panel-title">{title}</span><span class="{badge_cls}">{num}</span></div>',
                        unsafe_allow_html=True,
                    )
                    if img_arr is not None:
                        st.image(img_arr, caption=sub, use_container_width=True)
                    else:
                        st.info("Tidak ada ROI terdeteksi.")

    else:
        if res["roi_records"]:
            df_roi = pd.DataFrame(res["roi_records"])
            with st.container(border=True):
                st.markdown(
                    f'<div class="panel-hdr"><span class="panel-title">Rincian Ciri & Prediksi per ROI</span><span class="panel-meta">{len(df_roi)} ROI</span></div>',
                    unsafe_allow_html=True,
                )
                st.dataframe(df_roi, use_container_width=True, hide_index=True)
            st.download_button(
                "Unduh Data ROI (.csv)",
                data=df_roi.to_csv(index=False).encode("utf-8"),
                file_name="rincian_roi_benih_ikan.csv",
                mime="text/csv",
                type="primary",
            )
        else:
            st.info("Tidak ada ROI terdeteksi pada citra ini.")


def _render_tab_evaluation() -> None:
    dfs = get_eval_csvs()
    df_eval = dfs["eval_test"]
    df_roi = dfs["roi_metrics"]
    df_anova = dfs["anova"]
    df_tahap1 = dfs["tahap1"]

    k1, k2, k3, k4 = st.columns(4, gap="small")
    cards = [
        (k1, "Akurasi ROI (Test)", "89,34%", "8.386 ROI Uji · Macro F1 71,34%", False),
        (k2, "MAE Hitung Ekor", "3,092", "95% CI: 2,524–3,745 ekor", True),
        (k3, "Akurasi Within-1", "64,29%", "Exact Match: 35,71% (294 Citra)", False),
        (k4, "Cakupan Watershed", "94,83%", "Dataset: 1.717 Citra · 21.616 GT", False),
    ]
    for col_obj, lbl, val, sub, hl in cards:
        val_cls = "eval-val highlight" if hl else "eval-val"
        col_obj.markdown(
            f"""
            <div class="eval-card">
                <div class="eval-lbl">{lbl}</div>
                <div class="{val_cls}">{val}</div>
                <div class="eval-sub">{sub}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        '<div class="sec-head"><span class="sec-pill">Hasil</span><span class="sec-title">Evaluasi Kinerja Model &amp; Signifikansi Fitur</span></div>',
        unsafe_allow_html=True,
    )

    ch1, ch2 = st.columns(2, gap="medium")
    with ch1:
        with st.container(border=True):
            st.markdown(
                '<div class="panel-hdr"><span class="panel-title">MAE per Tingkat Kepadatan</span><span class="panel-meta">Set Uji (N = 294)</span></div>',
                unsafe_allow_html=True,
            )
            df_dens = df_eval[df_eval["Kategori"] != "ALL_TEST"].copy()
            fig, ax = plt.subplots(figsize=(5.4, 3.4), dpi=160)
            fig.patch.set_facecolor(SURFACE)
            ax.set_facecolor(SURFACE)
            bar_cols = ["#94A3B8", OCEAN, NAVY, AMBER]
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
                    fontweight="bold",
                    color=NAVY,
                )
            ax.set_ylim(0, max(df_dens["MAE"]) * 1.22)
            ax.set_ylabel("MAE (ekor/citra)", fontsize=9, color=INK_MUTED)
            ax.yaxis.grid(True, linestyle="--", linewidth=0.6, color=BORDER, alpha=0.9)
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
                '<div class="panel-hdr"><span class="panel-title">Top 8 Fitur Pembeda (ANOVA F-Score)</span><span class="panel-meta">p &lt; 0,000001</span></div>',
                unsafe_allow_html=True,
            )
            top8 = df_anova.head(8).iloc[::-1]
            fig2, ax2 = plt.subplots(figsize=(5.4, 3.4), dpi=160)
            fig2.patch.set_facecolor(SURFACE)
            ax2.set_facecolor(SURFACE)
            cols2 = [AMBER if i >= len(top8) - 2 else OCEAN for i in range(len(top8))]
            bars2 = ax2.barh(top8["Fitur"], top8["ANOVA_F"], color=cols2, height=0.58)
            for b_bar in bars2:
                w_val = b_bar.get_width()
                ax2.text(
                    w_val + 35,
                    b_bar.get_y() + b_bar.get_height() / 2.0,
                    f"{w_val:.0f}",
                    va="center",
                    fontsize=8.5,
                    fontweight="bold",
                    color=NAVY,
                )
            ax2.set_xlim(0, max(top8["ANOVA_F"]) * 1.18)
            ax2.set_xlabel("ANOVA F-Score", fontsize=9, color=INK_MUTED)
            ax2.xaxis.grid(True, linestyle="--", linewidth=0.6, color=BORDER, alpha=0.9)
            ax2.set_axisbelow(True)
            ax2.spines["top"].set_visible(False)
            ax2.spines["right"].set_visible(False)
            ax2.spines["left"].set_color(BORDER_STRONG)
            ax2.spines["bottom"].set_color(BORDER_STRONG)
            ax2.tick_params(colors=INK_MUTED, labelsize=8.5)
            plt.tight_layout()
            st.pyplot(fig2, use_container_width=True)
            plt.close(fig2)

    st.markdown(
        '<div class="sec-head"><span class="sec-pill">Data</span><span class="sec-title">Tabel Metrik Klasifikasi &amp; Ablasi Praproses</span></div>',
        unsafe_allow_html=True,
    )
    t1, t2 = st.columns(2, gap="medium")
    with t1:
        with st.container(border=True):
            st.markdown(
                '<div class="panel-hdr"><span class="panel-title">Metrik Klasifikasi ROI per Kelas</span><span class="panel-meta">test/ · 8.386 ROI</span></div>',
                unsafe_allow_html=True,
            )
            st.dataframe(df_roi, use_container_width=True, hide_index=True)
    with t2:
        with st.container(border=True):
            st.markdown(
                '<div class="panel-hdr"><span class="panel-title">Perbandingan Filter Tahap 1</span><span class="panel-meta">valid/ · N = 316</span></div>',
                unsafe_allow_html=True,
            )
            st.dataframe(df_tahap1, use_container_width=True, hide_index=True)


def _render_tab_about() -> None:
    st.markdown(
        '<div class="sec-head"><span class="sec-pill">Metode</span><span class="sec-title">Arsitektur Pipeline 4 Tahap</span></div>',
        unsafe_allow_html=True,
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
            <div class="info-card">
                <div class="info-card-hdr">{ICON_CPU}<span>3–4. Fusi Ciri 87-Dim &amp; Klasifikasi</span></div>
                <ul class="info-list">
                    <li><strong>Ekstraksi Ciri:</strong> Menggabungkan <strong>19 ciri klasik</strong> (geometri, <em>skeletonization</em>, <em>convexity defects</em>, tekstur <strong>GLCM</strong> 4 orientasi) dengan <strong>64 dimensi PCA embedding ResNet18</strong> + <strong>4 probabilitas softmax CNN</strong>.</li>
                    <li><strong>Prediksi:</strong> <strong>SVM (RBF, C=5)</strong> menyaring <em>noise</em> (<code>0</code>) dan mengklasifikasikan ROI (<code>1, 2, 3+</code>), dilengkapi kalibrasi kontinu <strong>SVR</strong> pada klaster <code>3+</code>.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        '<div class="sec-head"><span class="sec-pill">Tim</span><span class="sec-title">Pengembang &amp; Pengampu (Kelompok 11)</span></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f"""
        <div class="info-card">
            <div class="info-card-hdr">{ICON_USERS}<span>Program Studi Teknik Informatika · Universitas Halu Oleo (Kendari)</span></div>
            <ul class="info-list">
                <li><strong>Anggota Kelompok 11:</strong> La Ode Muhamad Dirga (<code>E1E124007</code>) · Putu Eka Febriani (<code>E1E124013</code>) · Anissa Salsabila (<code>E1E124029</code>)</li>
                <li><strong>Mata Kuliah:</strong> Pengolahan Citra Digital (<code>EEA65058</code>)</li>
                <li><strong>Dosen Pengampu:</strong> Rizal Adi Saputra, S.T., M.Kom</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    _inject_webapp_css()
    _render_top_navbar()

    with st.sidebar:
        st.markdown(
            """
            <div class="ctrl-banner">
                <span class="ctrl-title">Panel Uji Citra</span>
                <span class="ctrl-pill">Input</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(f'<div class="ctrl-sec-lbl">{ICON_IMAGE}<span>Sumber Citra</span></div>', unsafe_allow_html=True)
        mode = st.radio(
            "Sumber Citra",
            ["Pilih dari Dataset", "Upload Citra Baru", "Ambil Foto Kamera"],
            index=0,
            label_visibility="collapsed",
        )

        pil_input: Image.Image | None = None
        gt_count: int | None = None
        source_name = "-"

        if mode == "Pilih dari Dataset":
            st.markdown(
                f'<div class="ctrl-sec-lbl">{ICON_LAYERS}<span>Split &amp; Kepadatan</span></div>',
                unsafe_allow_html=True,
            )
            split_choice = st.selectbox(
                "Split Dataset",
                options=["test", "valid", "train"],
                format_func=lambda s: {"test": "Uji (test/)", "valid": "Validasi (valid/)", "train": "Latih (train/)"}[s],
                label_visibility="collapsed",
            )
            all_items = get_cached_dataset(split_choice)
            if all_items:
                cat_choice = st.selectbox(
                    "Filter Kepadatan",
                    options=[
                        "Semua",
                        "Rendah (1–5 ekor)",
                        "Sedang (6–15 ekor)",
                        "Tinggi (>15 ekor)",
                        "Kosong (0 ekor)",
                    ],
                    label_visibility="collapsed",
                )
                filtered = (
                    all_items
                    if cat_choice == "Semua"
                    else [it for it in all_items if it["category"] == cat_choice]
                )
                if filtered:
                    st.markdown(
                        f'<div class="ctrl-sec-lbl">{ICON_SCAN}<span>Pilih Citra ({len(filtered)} tersedia)</span></div>',
                        unsafe_allow_html=True,
                    )
                    chosen = st.selectbox(
                        "Pilih Citra Uji",
                        options=filtered,
                        format_func=lambda item: item["label"],
                        label_visibility="collapsed",
                    )
                    pil_input = Image.open(chosen["path"])
                    gt_count = chosen["gt"]
                    source_name = f"{split_choice}/{chosen['path'].name}"
                else:
                    st.info("Tidak ada citra pada kategori kepadatan ini.")
            else:
                st.warning(f"Folder dataset/{split_choice}/images tidak ditemukan.")
        elif mode == "Upload Citra Baru":
            st.markdown(
                f'<div class="ctrl-sec-lbl">{ICON_IMAGE}<span>Unggah Foto Wadah</span></div>',
                unsafe_allow_html=True,
            )
            up = st.file_uploader(
                "Unggah Foto Wadah Benih",
                type=["jpg", "jpeg", "png", "webp"],
                label_visibility="collapsed",
            )
            if up is not None:
                pil_input = Image.open(up)
                source_name = up.name
        else:
            st.markdown(
                f'<div class="ctrl-sec-lbl">{ICON_SCAN}<span>Kamera Langsung</span></div>',
                unsafe_allow_html=True,
            )
            cam = st.camera_input("Arahkan Kamera ke Wadah Benih", label_visibility="collapsed")
            if cam is not None:
                pil_input = Image.open(cam)
                source_name = "Kamera Langsung"

        st.markdown(
            f'<div class="ctrl-sec-lbl">{ICON_SLIDERS}<span>Praproses Wadah</span></div>',
            unsafe_allow_html=True,
        )
        auto_drop_rim = st.toggle(
            "Buang Tepi Baki Otomatis",
            value=True,
            help="Menyaring komponen tepi/bayangan baki yang panjang dan tipis agar tidak terhitung sebagai klaster 3+.",
        )
        margin_crop = st.slider(
            "Potong Tepi Wadah (%)",
            min_value=0,
            max_value=20,
            value=0,
            step=2,
            help="Gunakan bila foto baru memiliki pinggiran meja atau baki yang mencolok.",
        )

        st.markdown(
            """
            <div class="ctrl-arch">
                <div class="ctrl-arch-title">Pipeline Inferensi 4 Tahap</div>
                <div class="ctrl-arch-desc">
                    Praproses L* CLAHE + Median, pemecahan benih bersentuhan via Watershed, lalu klasifikasi fusi 87-dimensi.
                </div>
                <div class="ctrl-tags">
                    <span class="ctrl-tag">CIELAB</span>
                    <span class="ctrl-tag">Watershed</span>
                    <span class="ctrl-tag">GLCM</span>
                    <span class="ctrl-tag">ResNet18</span>
                    <span class="ctrl-tag">SVM–SVR</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    tab1, tab2, tab3 = st.tabs(
        ["Workspace Hitung", "Evaluasi & Dataset", "Metode & Tim"]
    )
    with tab1:
        _render_workspace_tab(pil_input, gt_count, source_name, margin_crop, auto_drop_rim)
    with tab2:
        _render_tab_evaluation()
    with tab3:
        _render_tab_about()


if __name__ == "__main__":
    main()
