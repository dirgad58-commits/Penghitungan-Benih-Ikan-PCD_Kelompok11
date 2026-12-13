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

# Clean Editorial / SaaS Design Tokens
INK = "#0F172A"
INK_MUTED = "#475569"
INK_SUBTLE = "#64748B"
SURFACE = "#FFFFFF"
BG_CANVAS = "#F8FAFC"
BG_SUBTLE = "#F1F5F9"
BORDER = "#E2E8F0"
BORDER_STRONG = "#CBD5E1"
ACCENT = "#0369A1"
ACCENT_LIGHT = "#E0F2FE"
TEAL = "#0D9488"
EMERALD = "#059669"
AMBER = "#D97706"

# Crisp Lucide-style inline SVG icons (16px / 18px)
ICON_FISH = (
    '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M6.5 12c.94-3.46 4.94-6 8.5-6 3.56 0 6.06 2.54 7 6-.94 3.47-3.44 6-7 6s-7.56-2.53-8.5-6Z"/>'
    '<path d="M18 12v.5"/><path d="M16 17.93a9.77 9.77 0 0 1 0-11.86"/>'
    '<path d="M7 10.67C7 8 5.58 5.97 2.73 5.5c-1 1.5-1 5 .23 6.5-1.24 1.5-1.24 5-.23 6.5C5.58 18.03 7 16 7 13.33"/>'
    '<path d="M10.46 7.26C10.2 5.88 9.17 4.24 8 3h5.8a2 2 0 0 1 1.98 1.67l.23 1.4"/>'
    '<path d="m16.01 17.93-.23 1.4A2 2 0 0 1 13.8 21H9.5a5.96 5.96 0 0 0 1.49-3.98"/>'
    "</svg>"
)
ICON_LAYERS = (
    '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="m12.83 2.18a2 2 0 0 0-1.66 0L2.6 6.08a1 1 0 0 0 0 1.83l8.58 3.91a2 2 0 0 0 1.66 0l8.58-3.9a1 1 0 0 0 0-1.83Z"/>'
    '<path d="m22 17.65-9.17 4.16a2 2 0 0 1-1.66 0L2 17.65"/>'
    '<path d="m22 12.65-9.17 4.16a2 2 0 0 1-1.66 0L2 12.65"/>'
    "</svg>"
)
ICON_FILTER = (
    '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
    '<polygon points="22 3 2 3 10 12.46 10 19 14 21 14 12.46 22 3"/>'
    "</svg>"
)
ICON_CLOCK = (
    '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
    '<circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/>'
    "</svg>"
)
ICON_TARGET = (
    '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
    '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>'
    "</svg>"
)
ICON_CHECK = (
    '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/>'
    "</svg>"
)
ICON_INFO = (
    '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
    '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/>'
    "</svg>"
)
ICON_CPU = (
    '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
    '<rect width="16" height="16" x="4" y="4" rx="2"/><rect width="6" height="6" x="9" y="9" rx="1"/>'
    '<path d="M15 2v2"/><path d="M15 20v2"/><path d="M2 15h2"/><path d="M2 9h2"/>'
    '<path d="M20 15h2"/><path d="M20 9h2"/><path d="M9 2v2"/><path d="M9 20v2"/>'
    "</svg>"
)
ICON_USERS = (
    '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/>'
    '<path d="M22 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/>'
    "</svg>"
)


st.set_page_config(
    page_title="Hitung Benih Ikan · PCD UHO",
    page_icon="🐟",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _inject_clean_css() -> None:
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

        html, body, [class*="css"] {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
            -webkit-font-smoothing: antialiased;
        }}
        .stApp {{
            background-color: {BG_CANVAS};
            color: {INK};
        }}
        /* Reduce excess Streamlit top padding & keep header unobtrusive */
        header[data-testid="stHeader"] {{
            background: transparent !important;
        }}
        .block-container {{
            padding-top: 1.4rem !important;
            padding-bottom: 2.5rem !important;
            max-width: 1320px;
        }}
        /* Clean Light Sidebar (Linear / Vercel / Stripe style) */
        section[data-testid="stSidebar"] {{
            background-color: {SURFACE};
            border-right: 1px solid {BORDER};
        }}
        section[data-testid="stSidebar"] .block-container {{
            padding-top: 1.25rem !important;
        }}
        .sb-brand {{
            display: flex;
            align-items: center;
            gap: 10px;
            padding-bottom: 14px;
            margin-bottom: 14px;
            border-bottom: 1px solid {BORDER};
        }}
        .sb-brand-icon {{
            width: 34px;
            height: 34px;
            border-radius: 8px;
            background: {ACCENT_LIGHT};
            color: {ACCENT};
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }}
        .sb-brand-title {{
            font-size: 14px;
            font-weight: 700;
            color: {INK};
            line-height: 1.2;
        }}
        .sb-brand-sub {{
            font-size: 11.5px;
            color: {INK_SUBTLE};
            font-family: 'JetBrains Mono', monospace;
        }}
        .sb-section-lbl {{
            font-size: 11px;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: {INK_SUBTLE};
            margin: 14px 0 6px 0;
        }}
        .sb-arch-box {{
            background: {BG_CANVAS};
            border: 1px solid {BORDER};
            border-radius: 8px;
            padding: 12px;
            margin-top: 16px;
        }}
        .sb-tag-row {{
            display: flex;
            flex-wrap: wrap;
            gap: 5px;
            margin-top: 8px;
        }}
        .sb-tag {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 10.5px;
            font-weight: 500;
            color: {INK_MUTED};
            background: {SURFACE};
            border: 1px solid {BORDER};
            border-radius: 5px;
            padding: 2px 7px;
        }}
        section[data-testid="stSidebar"] [data-testid="stFileUploader"] section {{
            background-color: {BG_CANVAS};
            border: 1px dashed {BORDER_STRONG};
            border-radius: 8px;
        }}

        /* Sleek Top App Header (replaces giant AI-slop gradient banner) */
        .app-topbar {{
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 12px;
            padding: 0 0 16px 0;
            margin-bottom: 14px;
            border-bottom: 1px solid {BORDER};
        }}
        .app-title-wrap {{
            display: flex;
            flex-direction: column;
            gap: 3px;
        }}
        .app-eyebrow {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 11.5px;
            font-weight: 500;
            color: {ACCENT};
            letter-spacing: 0.02em;
        }}
        .app-title {{
            font-size: 23px;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: {INK};
            margin: 0;
            line-height: 1.2;
        }}
        .app-subtitle {{
            font-size: 13px;
            color: {INK_SUBTLE};
            margin: 0;
        }}
        .status-chip {{
            display: inline-flex;
            align-items: center;
            gap: 7px;
            background: {SURFACE};
            border: 1px solid {BORDER};
            border-radius: 999px;
            padding: 6px 12px;
            font-size: 12px;
            font-weight: 500;
            color: {INK_MUTED};
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }}
        .status-dot {{
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background: {EMERALD};
        }}

        /* Underline Tabs */
        .stTabs [data-baseweb="tab-list"] {{
            gap: 24px;
            background: transparent;
            border-bottom: 1px solid {BORDER};
            padding-bottom: 0;
            margin-bottom: 16px;
        }}
        .stTabs [data-baseweb="tab"] {{
            background: transparent !important;
            border: none !important;
            border-bottom: 2px solid transparent !important;
            border-radius: 0 !important;
            padding: 8px 2px 10px 2px !important;
            font-size: 13.5px;
            font-weight: 500;
            color: {INK_SUBTLE};
        }}
        .stTabs [data-baseweb="tab"]:hover {{
            color: {INK};
        }}
        .stTabs [aria-selected="true"] {{
            background: transparent !important;
            color: {INK} !important;
            font-weight: 600 !important;
            border-bottom: 2px solid {ACCENT} !important;
        }}
        .stTabs [data-baseweb="tab-highlight"] {{
            display: none !important;
        }}

        /* Crisp KPI Cards */
        .kpi-card {{
            background: {SURFACE};
            border: 1px solid {BORDER};
            border-radius: 10px;
            padding: 15px 16px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
            height: 100%;
        }}
        .kpi-card.primary {{
            border-color: #BAE6FD;
            background: linear-gradient(180deg, #FFFFFF 0%, #F0F9FF 100%);
        }}
        .kpi-top {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 8px;
        }}
        .kpi-lbl {{
            font-size: 12px;
            font-weight: 500;
            color: {INK_SUBTLE};
        }}
        .kpi-icon {{
            width: 28px;
            height: 28px;
            border-radius: 7px;
            background: {BG_SUBTLE};
            color: {INK_MUTED};
            display: flex;
            align-items: center;
            justify-content: center;
        }}
        .kpi-card.primary .kpi-icon {{
            background: {ACCENT_LIGHT};
            color: {ACCENT};
        }}
        .kpi-val {{
            font-family: 'Inter', sans-serif;
            font-variant-numeric: tabular-nums;
            font-size: 27px;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: {INK};
            line-height: 1.15;
        }}
        .kpi-card.primary .kpi-val {{
            color: {ACCENT};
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
            border-radius: 8px;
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
            background: #F0F9FF;
            border-color: #BAE6FD;
            color: #075985;
        }}
        .gt-bar.warn {{
            background: #FFFBEB;
            border-color: #FDE68A;
            color: #92400E;
        }}
        .gt-bar-left {{
            display: flex;
            align-items: center;
            gap: 8px;
            font-weight: 600;
        }}
        .gt-bar-metrics {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 12px;
            font-variant-numeric: tabular-nums;
        }}

        /* Editorial Section Headers */
        .sec-head {{
            display: flex;
            flex-wrap: wrap;
            align-items: baseline;
            justify-content: space-between;
            gap: 8px;
            margin: 22px 0 10px 0;
        }}
        .sec-title {{
            font-size: 15px;
            font-weight: 600;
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
            font-size: 12px;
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

        /* Card Headers inside st.container(border=True) */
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
        .step-num {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 11px;
            font-weight: 600;
            color: {ACCENT};
            background: {ACCENT_LIGHT};
            padding: 2px 7px;
            border-radius: 5px;
        }}

        /* Clean Info / Method Cards */
        .info-card {{
            background: {SURFACE};
            border: 1px solid {BORDER};
            border-radius: 10px;
            padding: 18px 20px;
            height: 100%;
        }}
        .info-card-hdr {{
            display: flex;
            align-items: center;
            gap: 8px;
            font-size: 14px;
            font-weight: 600;
            color: {INK};
            margin-bottom: 10px;
        }}
        .info-card-hdr svg {{
            color: {ACCENT};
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
            background: {BG_SUBTLE};
            color: {INK};
            padding: 1px 5px;
            border-radius: 4px;
        }}

        /* Crisp Secondary / Primary Buttons */
        .stDownloadButton > button {{
            background-color: {SURFACE} !important;
            color: {INK} !important;
            border: 1px solid {BORDER_STRONG} !important;
            border-radius: 8px !important;
            font-size: 13px !important;
            font-weight: 500 !important;
            padding: 6px 14px !important;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04) !important;
        }}
        .stDownloadButton > button:hover {{
            background-color: {BG_SUBTLE} !important;
            border-color: {INK_SUBTLE} !important;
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
    primary: bool = False,
) -> None:
    cls = "kpi-card primary" if primary else "kpi-card"
    col.markdown(
        f"""
        <div class="{cls}">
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


def _render_topbar() -> None:
    st.markdown(
        """
        <div class="app-topbar">
            <div class="app-title-wrap">
                <span class="app-eyebrow">EEA65058 · PENGOLAHAN CITRA DIGITAL · UHO</span>
                <h1 class="app-title">Penghitungan Otomatis Benih Ikan</h1>
                <p class="app-subtitle">
                    CLAHE CIELAB (L*) · Segmentasi ΔE &amp; Watershed Selektif · Fusi 87-Dim (19 Ciri + ResNet18) · SVM–SVR
                </p>
            </div>
            <div class="status-chip">
                <span class="status-dot"></span>
                <span>Pipeline Aktif · SVM-RBF + SVR 3+</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_section_header(title: str, desc: str = "", right_html: str = "") -> None:
    right = right_html if right_html else f'<span class="sec-desc">{desc}</span>'
    st.markdown(
        f"""
        <div class="sec-head">
            <span class="sec-title">{title}</span>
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
        primary=True,
    )
    _render_kpi_card(
        c2,
        "Total Kandidat ROI",
        f"{res['total_rois']}",
        f"ROI Benih Aktif: {sum(c_counts[1:])}",
        ICON_LAYERS,
    )
    _render_kpi_card(
        c3,
        "Noise Dibuang (Kelas 0)",
        f"{c_counts[0]}",
        "Riak air &amp; pantulan wadah",
        ICON_FILTER,
    )
    _render_kpi_card(
        c4,
        "Waktu Inferensi",
        f"{res['elapsed_ms']:.0f} ms",
        f"Sumber: {source_name}",
        ICON_CLOCK,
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
                <div class="gt-bar-metrics">
                    Asli: {gt_count} ekor &nbsp;|&nbsp; Prediksi: {res['total_ikan']} ekor &nbsp;|&nbsp; Selisih: {sign}{diff} ekor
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
    _render_section_header("Hasil Deteksi & Penghitungan", right_html=legend_html)

    col_in, col_out = st.columns(2, gap="medium")
    with col_in:
        with st.container(border=True):
            st.markdown(
                f"""
                <div class="panel-hdr">
                    <span class="panel-title">Citra Input</span>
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

    dl1, dl2, _ = st.columns([1.15, 1.15, 3.2])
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
                        <span class="step-num">{num}</span>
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
    _render_kpi_card(k1, "Akurasi ROI (Test)", "89,34%", "8.386 ROI Uji · Macro F1 71,34%", ICON_TARGET)
    _render_kpi_card(
        k2,
        "MAE Hitung Ekor",
        "3,092",
        "95% CI: 2,524–3,745 ekor",
        ICON_FISH,
        primary=True,
    )
    _render_kpi_card(k3, "Akurasi Within-1", "64,29%", "Exact Match: 35,71% (294 Citra)", ICON_CHECK)
    _render_kpi_card(k4, "Cakupan Watershed", "94,83%", "Dataset: 1.717 Citra · 21.616 GT", ICON_LAYERS)

    _render_section_header(
        "Analisis Kinerja Model (Set Uji)",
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
            bar_cols = ["#94A3B8", "#38BDF8", "#0284C7", "#0F172A"]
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
            cols2 = [ACCENT if i >= len(top8) - 2 else "#64748B" for i in range(len(top8))]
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

    _render_section_header("Tabel Evaluasi Rinci", desc="Metrik per kelas ROI dan ablasi filter tahap praproses")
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

    _render_section_header("Tim Pengembang & Pengampu")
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
    _inject_clean_css()
    _render_topbar()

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

        st.markdown('<div class="sb-section-lbl">Sumber Input</div>', unsafe_allow_html=True)
        mode = st.radio(
            "Sumber Citra",
            ["Contoh Dataset Uji", "Upload Citra Baru", "Ambil Foto Kamera"],
            index=0,
            label_visibility="collapsed",
        )

        st.markdown('<div class="sb-section-lbl">Praproses Wadah</div>', unsafe_allow_html=True)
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
                st.markdown('<div class="sb-section-lbl">Sampel Dataset (test/)</div>', unsafe_allow_html=True)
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
            st.markdown('<div class="sb-section-lbl">Unggah Berkas</div>', unsafe_allow_html=True)
            up = st.file_uploader(
                "Unggah Foto Wadah Benih",
                type=["jpg", "jpeg", "png", "webp"],
                label_visibility="collapsed",
            )
            if up is not None:
                pil_input = Image.open(up)
                source_name = up.name
        else:
            st.markdown('<div class="sb-section-lbl">Kamera Langsung</div>', unsafe_allow_html=True)
            cam = st.camera_input("Arahkan Kamera ke Wadah Benih", label_visibility="collapsed")
            if cam is not None:
                pil_input = Image.open(cam)
                source_name = "Kamera Langsung"

        st.markdown(
            """
            <div class="sb-arch-box">
                <div style="font-size:11.5px;font-weight:600;color:#0F172A;">Arsitektur Model</div>
                <div style="font-size:11.5px;color:#64748B;margin-top:2px;">Fusi 87-Dimensi + Kalibrasi 3+</div>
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
