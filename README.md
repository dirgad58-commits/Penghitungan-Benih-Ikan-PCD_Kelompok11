# Penghitungan Otomatis Benih Ikan — Aplikasi Streamlit & Paket Proyek Akhir PCD

Aplikasi web interaktif (**Streamlit**) dan repositori proyek akhir **Pengolahan Citra Digital (EEA65058)** — Program Studi Teknik Informatika, **Universitas Halu Oleo (UHO)**.

Sistem menghitung jumlah benih ikan air tawar (*nila, lele, patin*) dalam wadah secara otomatis melalui **4 tahap terintegrasi**:
1. **Praproses (`CIELAB L*`):** `CLAHE (clipLimit=1.5, 8×8)` + `Median Filter 5×5`.
2. **Segmentasi & Penyempurnaan:** `Adaptive Threshold` + jarak warna `ΔE CIELAB`, morfologi `3×3`, serta pemecahan klaster **Watershed Selektif**.
3. **Ekstraksi & Fusi Ciri (`87-Dim`):** **19 ciri klasik** (geometri, *skeleton*, *convexity defects*, **GLCM 4 orientasi**) + **64 PCA *embedding* ResNet18** + **4 probabilitas *softmax* CNN**.
4. **Klasifikasi & Estimasi:** `SVM (RBF, C=5)` menyaring *noise* (`0`) dan mengklasifikasikan ROI (`1, 2, 3+`), dilengkapi kalibrasi kontinu **SVR** untuk klaster padat `3+`.

---

## 1. Struktur Repositori

```text
Penghitungan-Benih-Ikan-PCD/
├── app.py                              # Frontend Streamlit bertema palet poster (Poppins)
├── core/
│   ├── __init__.py
│   └── pipeline.py                     # Backend inferensi 4 tahap & visualisasi ROI
├── .streamlit/
│   └── config.toml                     # Konfigurasi tema warna (#082542, #1D7AB2, #F5A623, #EEF6FA)
├── dokumen/                            # Penyimpanan notebook utama, poster, PPT, & paper
│   ├── notebook/
│   │   └── PCD_Penghitungan_Benih_Ikan.ipynb
│   ├── poster/
│   ├── ppt/
│   ├── paper/
│   └── README.md
├── dataset/                            # 1.717 citra terverifikasi (train 1.107, valid 316, test 294)
│   ├── train/ (images & labels)
│   ├── valid/ (images & labels)
│   └── test/  (images & labels)
├── output/
│   ├── resnet18_ft_best.pt             # Bobot ResNet18 hasil fine-tuning (42,72 MB)
│   ├── pipeline_bundle.joblib          # Scaler, PCA, SVM, & SVR_3p (2,34 MB)
│   ├── evaluasi_test.csv               # Metrik evaluasi test/ per kepadatan
│   ├── metrik_klasifikasi_roi_test.csv # Precision, Recall, F1 per kelas ROI
│   ├── tahap1_clahe_kernel_valid.csv   # Perbandingan metode filter praproses
│   └── anova_19_fitur_test.csv         # Peringkat ANOVA F-score 19 ciri klasik
├── figures/                            # Visualisasi & grafik hasil eksperimen
├── requirements.txt                    # Dependensi deploy Streamlit Community Cloud
├── .gitignore
└── README.md
```

---

## 2. Cara Menjalankan Aplikasi Streamlit

### A. Menjalankan di Lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```

### B. Deploy ke Streamlit Community Cloud (Gratis dari GitHub)
1. Push seluruh repositori ini ke GitHub *(file besar duplikat `dataset.zip` dan aset kerja lokal otomatis diabaikan oleh `.gitignore`)*.
2. Buka [share.streamlit.io](https://share.streamlit.io) → **Create app**.
3. Pilih repositori GitHub, branch `main`, dan **Main file path:** `app.py`.
4. Klik **Deploy** — aplikasi otomatis membaca bobot model dari `output/` dan contoh uji dari `dataset/test/`.

---

## 3. Ringkasan Kinerja Model (`test/`, N = 294 Citra, 8.386 ROI)
- **Akurasi Klasifikasi ROI:** `89,34%` *(Macro F1: `71,34%`, Binary F1: `82,78%`)*
- **MAE Hitung Ekor:** `3,092` ekor/citra *(95% Bootstrap CI: `2,524–3,745`)*
- **Exact Match:** `35,71%` | **Within-1 Ekor:** `64,29%`
- **Cakupan Segmentasi *Watershed Selektif*:** `94,83%`

---

## 4. Tim & Pengampu
- **Anggota Kelompok:** Anissa Salsabila · La Ode Muhamad Dirga (`E1E124007`) · Putu Eka Febriani
- **Mata Kuliah:** Pengolahan Citra Digital (`EEA65058`)
- **Dosen Pengampu:** Prof. Dr. Ir. Laode Muhammad Golok Jaya, S.T., M.T.; Rizal Adi Saputra, S.T., M.Kom.
- **Program Studi:** Teknik Informatika, Universitas Halu Oleo (Kendari)

---

## 5. Sumber Data & Etika Penggunaan AI
- **Sumber Data (`dataset/`):** Kurasi `1.717` citra benih ikan air tawar multi-spesies (*nila, lele, patin*) dari gabungan citra pengambilan lapangan berizin serta dataset publik beranotasi (Roboflow / Mendeley / FCDataZJU) yang diseragamkan ke `1` kelas (`bibit ikan`) dengan pemisahan split `train`/`valid`/`test` bebas duplikat (`MD5 = 0` irisan lintas split).
- **Pernyataan Penggunaan AI:** Asisten AI digunakan untuk membantu penataan kode notebook, perancangan antarmuka Streamlit, serta penstrukturan dokumentasi; seluruh eksekusi model, validasi metrik evaluasi, dan verifikasi akhir diperiksa langsung oleh penulis.
