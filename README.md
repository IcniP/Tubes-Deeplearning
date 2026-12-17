# Tugas Besar Deep Learning (IF25-40401) — Reimplementasi **SolarFlareNet**

Reimplementasi berbasis **PyTorch** dari paper:
> **Operational prediction of solar flares using a transformer-based framework**  
> Yasser Abduallah, Jason T. L. Wang, Haimin Wang, & Yan Xu (*Scientific Reports*, 2023, 13:13665)  
> DOI: https://doi.org/10.1038/s41598-023-40884-1

Menggunakan dataset publik dari grup riset yang sama (NJIT Institute for Space Weather Sciences):
> **Predicting Solar Flares Using a Long Short-Term Memory Network** (Liu et al., 2019, *ApJ* 877, 121)  
> Sumber dataset: https://web.njit.edu/~wangj/LSTMpredict/

---

## Struktur Repositori

```text
tubes deep learning/
├── data/
│   └── raw/                          # Dataset NJIT (C, M, M5) + Table2README.txt
├── notebooks/
│   ├── 03_SolarFlareNet_Imbalance_ClassWeight_and_Preprocessing.ipynb  # Notebook utama (aktif): bobot imbalance, transformasi non-linear, & visualisasi preprocessing
│   └── arsip/
│       ├── 01_SolarFlareNet_Reimplementation_and_Experiments.ipynb     # Arsip tahap pendahuluan (modular src/)
│       └── 02_SolarFlareNet_Colab_L4_RunAndGo.ipynb                    # Arsip jalur implementasi tambahan (dataset 2023 + 10-Fold CV)
├── src/
│   ├── __init__.py
│   ├── config.py                     # Konfigurasi ImbalanceModelConfig, SHARP, & target metrik paper
│   ├── dataset.py                    # Akuisisi NJIT, transformasi non-linear, delta temporal, GWN terkendali
│   ├── export.py                     # Ekspor, pemuatan ulang, dan inferensi model format .joblib
│   ├── models.py                     # SolarFlareNet (NB03: GELU, residual LSTM, dual pooling), 4 varian Ablation, SolarFlareNet+
│   ├── metrics.py                    # Bobot imbalance, Recall, Precision, ACC, BACC, TSS, BS, BSS, Isotonic Calibration
│   └── trainer.py                    # Training loop NB03 (ClassWeightedFocalLoss, AMP, EMA plateau, orkestrator RQ1-RQ3)
├── results/                          # Output NB03 tersimpan: 8 tabel CSV & 12 grafik PNG (300 DPI)
├── docs/
│   ├── Slide_Presentasi.pptx         # Slide presentasi sidang Tugas Besar
│   └── laporan_ieee/                 # Laporan teknis IEEE (main.tex, main.pdf, identitas.tex, tables/, figures/, evidence/)
├── PAPER_TO_CODE.md                  # Peta lengkap paper -> kode (studi utama NB03 & tahap pendahuluan)
├── requirements.txt                  # Dependensi Python
├── .gitignore
└── README.md
```

---

## Cara Menjalankan di Google Colab (Direkomendasikan — GPU L4)

### Opsi A (Studi Utama — Direkomendasikan) — Notebook 03: Bobot Data Imbalance (*Class Weighting*), Transformasi Non-Linear, & Visualisasi Preprocessing
[![Open In Colab (NB03 ClassWeight)](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IcniP/Tubes-Deeplearning/blob/main/notebooks/03_SolarFlareNet_Imbalance_ClassWeight_and_Preprocessing.ipynb)

1. Buka [notebooks/03_SolarFlareNet_Imbalance_ClassWeight_and_Preprocessing.ipynb](notebooks/03_SolarFlareNet_Imbalance_ClassWeight_and_Preprocessing.ipynb) di Google Colab atau VS Code Lokal (100% *self-contained*, tanpa ketergantungan folder `src/`).
2. Otomatis mengunduh dataset resmi **`https://web.njit.edu/~wangj/LSTMpredict/`** (`C.zip`, `M.zip`, `M5.zip`), menampilkan **DataFrame & visualisasi Seaborn/Matplotlib** sebelum vs sesudah preprocessing, serta menjalankan 18 eksperimen **Bobot Kelas (*Class Weighting*)**, **Transformasi Non-Linear (`Min-Max`, `Signed Log1p`, `Yeo-Johnson`)**, dan **Kalibrasi Isotonic** pada adaptasi `SolarFlareNet`.

### Opsi B (Arsip Jalur Dataset 2023) — Notebook Standalone *Run-and-Go*
[![Open In Colab (L4 Run-and-Go)](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IcniP/Tubes-Deeplearning/blob/main/notebooks/arsip/02_SolarFlareNet_Colab_L4_RunAndGo.ipynb)

1. Buka [notebooks/arsip/02_SolarFlareNet_Colab_L4_RunAndGo.ipynb](notebooks/arsip/02_SolarFlareNet_Colab_L4_RunAndGo.ipynb) di Google Colab.
2. Menyediakan jalur implementasi tambahan untuk **dataset resmi SolarFlareNet 2023 (12-menit, 2010–2022)** beserta filter kualitas halaman 6 paper dan **10-Fold AR-Grouped Cross-Validation** (arsip implementasi; belum dieksekusi sebagai hasil laporan).

### Opsi C (Arsip Tahap Pendahuluan) — Notebook Modular (`src/`)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IcniP/Tubes-Deeplearning/blob/main/notebooks/arsip/01_SolarFlareNet_Reimplementation_and_Experiments.ipynb)

1. Buka [notebooks/arsip/01_SolarFlareNet_Reimplementation_and_Experiments.ipynb](notebooks/arsip/01_SolarFlareNet_Reimplementation_and_Experiments.ipynb) (mengimpor modul `src/` untuk eksplorasi pendahuluan baseline SHARP-9, studi ablasi `>=C`, Focal Loss, All-40, dan `SolarFlareNet+`).

---

## Cara Menjalankan di VS Code (Lokal dengan GPU NVIDIA / CPU)

### 1. Buat Virtual Environment (disarankan di Drive E / folder proyek)
Buka folder `tubes deep learning` di **VS Code**, lalu buka Terminal (`Ctrl + ~`) dan jalankan:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install PyTorch (dengan CUDA untuk GPU NVIDIA GTX 1660) & Dependensi
```powershell
# PyTorch dengan dukungan CUDA 12.x (sesuaikan jika memakai CPU saja)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# Dependensi data science & Jupyter
pip install -r requirements.txt
```

> **Tips jika ingin jalan tanpa GPU (CPU-only):** ganti perintah pertama dengan `pip install torch`.

### 3. Jalankan Notebook di VS Code
1. Buka `notebooks/03_SolarFlareNet_Imbalance_ClassWeight_and_Preprocessing.ipynb` (atau `notebooks/arsip/01_SolarFlareNet_Reimplementation_and_Experiments.ipynb` untuk tahap pendahuluan).
2. Klik **Select Kernel** di pojok kanan atas VS Code -> pilih interpreter `.venv` yang baru dibuat.
3. Klik **Run All** (atau jalankan per sel dari atas ke bawah).
4. Semua tabel hasil (`.csv`) dan grafik resolusi tinggi (`.png`, 300 DPI) akan otomatis tersimpan di folder `results/`.

---

## Ringkasan Eksperimen yang Disediakan

1. **Reproduksi Baseline SolarFlareNet (24-jam)**:
   - Kelas `>=C`, `>=M`, `>=M5.0` menggunakan 9 parameter SHARP, sequence `m=10`, Min-Max Normalization, GWN Augmentation (`5% std`), dan **Isotonic Regression Calibration**.
   - Menghitung **Capaian = hasil ÷ angka paper** sesuai rubrik Tugas Besar.
2. **Ablation Study (Table 6 Paper)**:
   - Membandingkan `SolarFlareNet` penuh terhadap `SolarFlareNet-Conv`, `SolarFlareNet-L`, `SolarFlareNet-ConvL`, dan `SolarFlareNet-T`.
3. **3 Eksperimen Tambahan (Peningkatan Kinerja)**:
   - **Exp 1**: *Focal Loss* (`gamma=2.0`) + *Class Weights* untuk *class imbalance* ekstrem.
   - **Exp 2**: *Feature Expansion* dari 9 parameter SHARP menjadi 40 fitur (25 SHARP + 15 Flare History).
   - **Exp 3**: Arsitektur `SolarFlareNet+` (*Multi-Scale Conv1D + BiLSTM + Pre-LN Transformer + Attention Pooling + CosineAnnealingLR + Optimal TSS Threshold Tuning*).

---

## Video Presentasi, Slide, & Laporan IEEE
- **Video Presentasi YouTube (maks. 15 menit):** https://youtu.be/D01gt9CfbRE
- **Slide Presentasi:** [docs/Slide_Presentasi.pptx](docs/Slide_Presentasi.pptx)
- **Laporan Teknis IEEE (4–6 halaman):** [docs/laporan_ieee/main.pdf](docs/laporan_ieee/main.pdf) (sumber LaTeX: [docs/laporan_ieee/main.tex](docs/laporan_ieee/main.tex))
- **Peta Paper ke Kode:** [PAPER_TO_CODE.md](PAPER_TO_CODE.md)

---

## Daftar Luaran Tugas Besar (IF25-40401)
- [x] Reimplementasi model & pipeline data sesuai paper (`src/`, `notebooks/`)
- [x] Peta paper ke kode terbaru selaras Notebook 03 (`PAPER_TO_CODE.md`)
- [x] Studi pembobotan ketimpangan kelas, transformasi non-linear, kalibrasi isotonic, & eksperimen pendahuluan (`notebooks/03_...`, `notebooks/arsip/01_...`)
- [x] Hasil eksekusi Notebook 03 tersimpan di `results/` (8 tabel CSV + 12 grafik 300 DPI)
- [x] Laporan teknis format IEEE di `docs/laporan_ieee/` (`main.tex` & `main.pdf`)
- [x] Slide presentasi ([docs/Slide_Presentasi.pptx](docs/Slide_Presentasi.pptx))
- [x] Video penjelasan YouTube: https://youtu.be/D01gt9CfbRE
- [x] Push final ke GitHub & buat release tag `v1.0`
