"""Aplikasi Streamlit Penghitungan Otomatis Benih Ikan (Poster Palette Edition)."""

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

NAVY_DARK = "#082542"
NAVY = "#0E335A"
BLUE = "#1D7AB2"
TEAL = "#24A6A6"
GOLD = "#F5A623"
GOLD_TEXT = "#D96B27"
BG_ICE = "#EEF6FA"
SLATE = "#47657A"


st.set_page_config(
    page_title="Hitung Benih Ikan · PCD UHO",
    page_icon="🐟",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _inject_poster_css() -> None:
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700;800;900&display=swap');

        html, body, [class*="css"] {{
            font-family: 'Poppins', sans-serif !important;
        }}
        .stApp {{
            background-color: {BG_ICE};
            color: {NAVY_DARK};
        }}
        section[data-testid="stSidebar"] {{
            background: linear-gradient(180deg, {NAVY_DARK} 0%, {NAVY} 65%, #124472 100%);
            border-right: 3px solid {GOLD};
        }}
        section[data-testid="stSidebar"] * {{
            color: #FFFFFF !important;
        }}
        section[data-testid="stSidebar"] .stSelectbox div[data-baseweb="select"] * ,
        section[data-testid="stSidebar"] input {{
            color: {NAVY_DARK} !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stFileUploader"] section {{
            background-color: rgba(255, 255, 255, 0.10);
            border: 1.5px dashed {GOLD};
            border-radius: 14px;
        }}
        section[data-testid="stSidebar"] [data-testid="stFileUploader"] button {{
            background-color: {GOLD} !important;
            color: {NAVY_DARK} !important;
            font-weight: 700 !important;
            border: none !important;
        }}
        .hero-banner {{
            background: linear-gradient(115deg, {NAVY_DARK} 0%, {NAVY} 55%, {BLUE} 100%);
            border-radius: 22px;
            padding: 24px 30px;
            color: #FFFFFF;
            box-shadow: 0 12px 28px rgba(8, 37, 66, 0.16);
            border-bottom: 5px solid {GOLD};
            margin-bottom: 18px;
        }}
        .hero-pill {{
            display: inline-block;
            background: {GOLD};
            color: {NAVY_DARK};
            font-size: 12px;
            font-weight: 800;
            letter-spacing: 0.6px;
            padding: 5px 14px;
            border-radius: 999px;
            margin-bottom: 10px;
        }}
        .hero-title {{
            font-size: 28px;
            font-weight: 900;
            line-height: 1.18;
            margin: 0 0 6px 0;
            color: #FFFFFF;
        }}
        .hero-title span {{
            color: {GOLD};
        }}
        .hero-sub {{
            font-size: 13.5px;
            font-weight: 500;
            color: #D6ECFA;
            margin: 0;
        }}
        .kpi-card {{
            background: #FFFFFF;
            border-radius: 18px;
            padding: 16px 18px;
            border: 1.5px solid #D1E7F5;
            box-shadow: 0 6px 16px rgba(14, 51, 90, 0.06);
            height: 100%;
        }}
        .kpi-card.gold {{
            border: 2.5px solid {GOLD};
            background: linear-gradient(180deg, #FFFDF8 0%, #FFF7E8 100%);
        }}
        .kpi-lbl {{
            font-size: 12.5px;
            font-weight: 700;
            color: {SLATE};
            text-transform: uppercase;
            letter-spacing: 0.4px;
            margin-bottom: 4px;
        }}
        .kpi-val {{
            font-size: 32px;
            font-weight: 900;
            color: {NAVY_DARK};
            line-height: 1.1;
        }}
        .kpi-card.gold .kpi-val {{
            color: {GOLD_TEXT};
        }}
        .kpi-sub {{
            font-size: 12px;
            font-weight: 600;
            color: {BLUE};
            margin-top: 4px;
        }}
        .stage-pill {{
            display: inline-block;
            background: {NAVY};
            color: #FFFFFF;
            font-size: 12.5px;
            font-weight: 700;
            padding: 4px 12px;
            border-radius: 999px;
            margin-bottom: 8px;
        }}
        .stage-pill.blue {{ background: {BLUE}; }}
        .stage-pill.gold {{ background: {GOLD}; color: {NAVY_DARK}; }}
        .sec-badge {{
            display: inline-flex;
            align-items: center;
            gap: 8px;
            background: {GOLD};
            color: {NAVY_DARK};
            font-size: 15px;
            font-weight: 800;
            padding: 6px 18px;
            border-radius: 999px;
            margin: 12px 0 12px 0;
        }}
        .gt-banner {{
            background: #FFFFFF;
            border-left: 6px solid {BLUE};
            border-radius: 12px;
            padding: 10px 16px;
            margin-top: 12px;
            font-size: 13.5px;
            font-weight: 600;
            color: {NAVY_DARK};
            box-shadow: 0 4px 12px rgba(8, 37, 66, 0.05);
        }}
        .stTabs [data-baseweb="tab-list"] {{
            gap: 10px;
            background: transparent;
        }}
        .stTabs [data-baseweb="tab"] {{
            background: #FFFFFF;
            border-radius: 12px 12px 0 0;
            padding: 10px 20px;
            font-weight: 700;
            color: {SLATE};
            border: 1.5px solid #D1E7F5;
        }}
        .stTabs [aria-selected="true"] {{
            background: {NAVY_DARK} !important;
            color: #FFFFFF !important;
            border-color: {NAVY_DARK} !important;
        }}
        .stDownloadButton > button, .stButton > button {{
            background-color: {GOLD};
            color: {NAVY_DARK};
            font-weight: 800;
            border: none;
            border-radius: 12px;
            padding: 8px 18px;
        }}
        .stDownloadButton > button:hover, .stButton > button:hover {{
            background-color: #E59514;
            color: {NAVY_DARK};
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


def _render_kpi_card(col, label: str, value: str, sub: str, is_gold: bool = False) -> None:
    cls = "kpi-card gold" if is_gold else "kpi-card"
    col.markdown(
        f"""
        <div class="{cls}">
            <div class="kpi-lbl">{label}</div>
            <div class="kpi-val">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_hero_banner() -> None:
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-pill">PROYEK AKHIR PCD (EEA65058) · TEKNIK INFORMATIKA UHO</div>
            <h1 class="hero-title">Penghitungan Otomatis <span>Benih Ikan</span></h1>
            <p class="hero-sub">
                Pipeline 4 Tahap: CLAHE CIELAB (L*) + Median 5×5 · Segmentasi ΔE &amp; Watershed Selektif ·
                Fusi 87-Dim (19 Ciri Geometri/Skeleton/GLCM + ResNet18) · Klasifikasi SVM–SVR
            </p>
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
        st.info("Pilih contoh citra uji, unggah foto wadah benih ikan, atau ambil foto lewat kamera di sidebar kiri.")
        return

    bundle, cnn_model = get_cached_models()

    # Jalankan pass awal untuk tahu daftar ROI ikan agar selector inspeksi akurat
    inspect_idx = int(st.session_state.get("inspect_fish_pos", 0))
    res = run_inference(
        pil_input,
        bundle,
        cnn_model,
        margin_crop_pct=margin_crop_pct,
        inspect_fish_idx=inspect_idx,
    )

    c1, c2, c3, c4 = st.columns(4)
    c_counts = res["class_counts"]
    _render_kpi_card(
        c1,
        "Total Benih Terhitung",
        f"{res['total_ikan']} Ekor",
        f"Kelas 1: {c_counts[1]} · Kelas 2: {c_counts[2]} · 3+: {c_counts[3]}",
        is_gold=True,
    )
    _render_kpi_card(
        c2,
        "Total Kandidat ROI",
        f"{res['total_rois']}",
        f"ROI Benih Aktif: {sum(c_counts[1:])}",
    )
    _render_kpi_card(
        c3,
        "Noise Dibuang (Kelas 0)",
        f"{c_counts[0]}",
        "Riak air / pantulan wadah",
    )
    _render_kpi_card(
        c4,
        "Waktu Inferensi",
        f"{res['elapsed_ms']:.0f} ms",
        f"Sumber: {source_name}",
    )

    if gt_count is not None:
        diff = res["total_ikan"] - gt_count
        sign = "+" if diff > 0 else ""
        st.markdown(
            f"""
            <div class="gt-banner">
                <strong>Verifikasi Label Uji (Ground Truth):</strong>
                Jumlah Asli = <strong>{gt_count} ekor</strong> &nbsp;|&nbsp;
                Prediksi Sistem = <strong>{res['total_ikan']} ekor</strong> &nbsp;|&nbsp;
                Selisih = <strong>{sign}{diff} ekor</strong>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div class="sec-badge">Hasil Deteksi &amp; Penghitungan</div>', unsafe_allow_html=True)
    col_in, col_out = st.columns(2, gap="medium")
    with col_in:
        st.image(res["input_rgb"], caption="Citra Input (Setelah Normalisasi)", use_container_width=True)
    with col_out:
        st.image(
            res["vis_pred"],
            caption=f"Hasil Prediksi SVM–SVR ({res['total_ikan']} Ekor · Kotak Hijau: 1, Emas: 2, Biru: 3+)",
            use_container_width=True,
        )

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

    st.markdown('<div class="sec-badge">Visualisasi Alur 4 Tahap Model</div>', unsafe_allow_html=True)

    fish_opts = res["fish_roi_options"]
    if fish_opts:
        sel_col, _ = st.columns([1.6, 3.4])
        with sel_col:
            selected_roi = st.selectbox(
                "Pilih ROI Benih untuk Inspeksi Ciri (Tahap 3):",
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
    with s1:
        st.markdown('<span class="stage-pill">1. Praproses (L*)</span>', unsafe_allow_html=True)
        st.image(res["vis_praproses"], caption="CLAHE (1,5) + Median 5×5", use_container_width=True)
    with s2:
        st.markdown('<span class="stage-pill blue">2. Segmentasi Biner</span>', unsafe_allow_html=True)
        st.image(res["vis_mask"], caption="Adaptive + ΔE CIELAB + Watershed", use_container_width=True)
    with s3:
        st.markdown('<span class="stage-pill blue">3. Ekstraksi Ciri ROI</span>', unsafe_allow_html=True)
        if res["vis_mosaic"] is not None:
            st.image(
                res["vis_mosaic"],
                caption=f"ROI #{res['inspected_roi_num']}: Patch · Skeleton · Defek · GLCM",
                use_container_width=True,
            )
        else:
            st.info("Tidak ada ROI terdeteksi.")
    with s4:
        st.markdown('<span class="stage-pill gold">4. Klasifikasi SVM–SVR</span>', unsafe_allow_html=True)
        st.image(
            res["vis_pred"],
            caption=f"Kelas 0 dibuang · Total {res['total_ikan']} Ekor",
            use_container_width=True,
        )

    if res["roi_records"]:
        with st.expander("Lihat Tabel Rincian Ciri & Prediksi per ROI"):
            st.dataframe(pd.DataFrame(res["roi_records"]), use_container_width=True, hide_index=True)


def _render_tab_evaluation() -> None:
    dfs = get_eval_csvs()
    df_eval = dfs["eval_test"]
    df_roi = dfs["roi_metrics"]
    df_anova = dfs["anova"]
    df_tahap1 = dfs["tahap1"]

    k1, k2, k3, k4 = st.columns(4)
    _render_kpi_card(k1, "Akurasi ROI (Test)", "89,34%", "8.386 ROI Uji · Macro F1 71,34%")
    _render_kpi_card(k2, "MAE Hitung Ekor", "3,092", "95% CI: 2,524–3,745 ekor", is_gold=True)
    _render_kpi_card(k3, "Akurasi Within-1", "64,29%", "Exact Match: 35,71% (294 Citra)")
    _render_kpi_card(k4, "Cakupan Watershed", "94,83%", "Dataset: 1.717 Citra · 21.616 GT")

    ch1, ch2 = st.columns(2, gap="medium")
    with ch1:
        st.markdown('<div class="sec-badge">MAE per Tingkat Kepadatan (Set Uji)</div>', unsafe_allow_html=True)
        df_dens = df_eval[df_eval["Kategori"] != "ALL_TEST"].copy()
        fig, ax = plt.subplots(figsize=(5.4, 3.6), dpi=150)
        fig.patch.set_facecolor("#FFFFFF")
        ax.set_facecolor("#FFFFFF")
        bar_cols = ["#8DA8BD", TEAL, BLUE, GOLD]
        bars = ax.bar(df_dens["Kategori"], df_dens["MAE"], color=bar_cols[: len(df_dens)], width=0.55)
        for b_bar in bars:
            val = b_bar.get_height()
            ax.text(
                b_bar.get_x() + b_bar.get_width() / 2.0,
                val + 0.14,
                f"{val:.3f}".replace(".", ","),
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
                color=NAVY_DARK,
            )
        ax.set_ylim(0, max(df_dens["MAE"]) * 1.2)
        ax.set_ylabel("MAE (ekor/citra)", fontsize=9.5, fontweight="bold", color=NAVY_DARK)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#B8D3E6")
        ax.spines["bottom"].set_color("#B8D3E6")
        ax.tick_params(colors=NAVY_DARK, labelsize=8.5)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with ch2:
        st.markdown('<div class="sec-badge">Top 8 Fitur Pembeda (ANOVA F-Score)</div>', unsafe_allow_html=True)
        top8 = df_anova.head(8).iloc[::-1]
        fig2, ax2 = plt.subplots(figsize=(5.4, 3.6), dpi=150)
        fig2.patch.set_facecolor("#FFFFFF")
        ax2.set_facecolor("#FFFFFF")
        cols2 = [GOLD if i >= len(top8) - 2 else BLUE for i in range(len(top8))]
        bars2 = ax2.barh(top8["Fitur"], top8["ANOVA_F"], color=cols2, height=0.62)
        for b_bar in bars2:
            w_val = b_bar.get_width()
            ax2.text(
                w_val + 35,
                b_bar.get_y() + b_bar.get_height() / 2.0,
                f"{w_val:.0f}",
                va="center",
                fontsize=8.5,
                fontweight="bold",
                color=NAVY_DARK,
            )
        ax2.set_xlim(0, max(top8["ANOVA_F"]) * 1.18)
        ax2.set_xlabel("ANOVA F-Score (p < 0,000001)", fontsize=9.5, fontweight="bold", color=NAVY_DARK)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
        ax2.spines["left"].set_color("#B8D3E6")
        ax2.spines["bottom"].set_color("#B8D3E6")
        ax2.tick_params(colors=NAVY_DARK, labelsize=8.5)
        plt.tight_layout()
        st.pyplot(fig2, use_container_width=True)
        plt.close(fig2)

    t1, t2 = st.columns(2, gap="medium")
    with t1:
        st.markdown("**Metrik Klasifikasi ROI per Kelas (`test/`, 8.386 ROI)**")
        st.dataframe(df_roi, use_container_width=True, hide_index=True)
    with t2:
        st.markdown("**Perbandingan Filter Tahap 1 (`valid/`, N = 316)**")
        st.dataframe(df_tahap1, use_container_width=True, hide_index=True)


def _render_tab_about() -> None:
    st.markdown('<div class="sec-badge">Arsitektur Pipeline 4 Tahap</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        st.markdown(
            """
            <div class="kpi-card">
                <div class="kpi-lbl">1–2. Praproses &amp; Segmentasi</div>
                <p style="font-size:13.5px;line-height:1.55;margin:6px 0 0 0;">
                • <strong>Praproses:</strong> Konversi ke ruang warna <strong>CIELAB</strong>, peningkatan kontras lokal kanal <code>L*</code> via <strong>CLAHE</strong> (<code>clipLimit=1.5</code>, <code>8×8</code>), dan reduksi pantulan lampu memakai <strong>Median Filter 5×5</strong>.<br>
                • <strong>Segmentasi:</strong> Gabungan <em>Adaptive Threshold</em> lokal + jarak warna <code>ΔE CIELAB</code>, dibersihkan dengan <em>Opening/Closing 3×3</em>, lalu pemecahan benih bersentuhan memakai <strong>Watershed Selektif</strong>.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="kpi-card">
                <div class="kpi-lbl">3–4. Fusi Ciri 87-Dim &amp; Klasifikasi</div>
                <p style="font-size:13.5px;line-height:1.55;margin:6px 0 0 0;">
                • <strong>Ekstraksi Ciri:</strong> Menggabungkan <strong>19 ciri klasik</strong> (geometri, <em>skeletonization</em>, <em>convexity defects</em>, tekstur <strong>GLCM</strong> 4 orientasi) dengan <strong>64 dimensi PCA embedding ResNet18</strong> + <strong>4 probabilitas softmax CNN</strong>.<br>
                • <strong>Prediksi:</strong> <strong>SVM (RBF, C=5)</strong> menyaring <em>noise</em> (<code>0</code>) dan mengklasifikasikan ROI (<code>1, 2, 3+</code>), dilengkapi kalibrasi kontinu <strong>SVR</strong> pada klaster <code>3+</code>.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div class="sec-badge">Tim Pengembang &amp; Pengampu</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="kpi-card">
            <div class="kpi-lbl">Program Studi Teknik Informatika · Universitas Halu Oleo (Kendari)</div>
            <p style="font-size:14px;line-height:1.65;margin:8px 0 0 0;">
                • <strong>Anggota Kelompok:</strong> Anissa Salsabila · La Ode Muhamad Dirga (<code>E1E124007</code>) · Putu Eka Febriani<br>
                • <strong>Mata Kuliah:</strong> Pengolahan Citra Digital (<code>EEA65058</code>)<br>
                • <strong>Dosen Pengampu:</strong> Rizal Adi Saputra, S.T., M.Kom
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    _inject_poster_css()
    _render_hero_banner()

    samples = get_cached_samples()

    with st.sidebar:
        st.markdown("### Panel Uji Citra")
        st.caption("Pilih sumber gambar untuk dihitung otomatis:")
        mode = st.radio(
            "Sumber Citra",
            ["Contoh Dataset Uji", "Upload Citra Baru", "Ambil Foto Kamera"],
            index=0,
        )

        margin_crop = st.slider(
            "Potong Tepi Wadah (%)",
            min_value=0,
            max_value=20,
            value=0,
            step=2,
            help="Gunakan bila foto baru memiliki pinggiran meja/baki yang terlalu mencolok.",
        )

        pil_input: Image.Image | None = None
        gt_count: int | None = None
        source_name = "-"

        if mode == "Contoh Dataset Uji":
            if samples:
                chosen = st.selectbox(
                    "Pilih Citra Uji (test/):",
                    options=samples,
                    format_func=lambda item: item["label"],
                )
                pil_input = Image.open(chosen["path"])
                gt_count = chosen["gt"]
                source_name = chosen["path"].name
            else:
                st.warning("Folder dataset/test/images tidak ditemukan.")
        elif mode == "Upload Citra Baru":
            up = st.file_uploader("Unggah Foto Wadah Benih", type=["jpg", "jpeg", "png", "webp"])
            if up is not None:
                pil_input = Image.open(up)
                source_name = up.name
        else:
            cam = st.camera_input("Arahkan Kamera ke Wadah Benih")
            if cam is not None:
                pil_input = Image.open(cam)
                source_name = "Kamera Langsung"

        st.markdown("---")
        st.markdown("**Palet & Arsitektur**")
        st.caption("SVM-RBF (87-Dim) + SVR 3+ · ResNet18 Fine-Tuned · CIELAB Watershed")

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
