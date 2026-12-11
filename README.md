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
│   ├── 01_SolarFlareNet_Reimplementation_and_Experiments.ipynb         # Notebook modular (VS Code / Colab)
│   ├── 02_SolarFlareNet_Colab_L4_RunAndGo.ipynb                        # Notebook standalone dataset 2023 + 10-Fold CV
│   └── 03_SolarFlareNet_Imbalance_ClassWeight_and_Preprocessing.ipynb  # Notebook standalone bobot imbalance + visualisasi preprocessing (NJIT LSTMpredict)
├── src/
│   ├── __init__.py
│   ├── config.py                     # Konfigurasi eksperimen, daftar SHARP-9, target metrik paper
│   ├── dataset.py                    # Min-Max (Eq. 8), sequence m=10 + zero-padding, GWN augmentation
│   ├── models.py                     # SolarFlareNet (Fig. 3), 4 varian Ablation (Table 6), SolarFlareNet+
│   ├── metrics.py                    # Recall, Precision, ACC, BACC, TSS, BS, BSS, Isotonic Calibration
│   └── trainer.py                    # Training loop (GPU AMP, Focal/CE Loss, Early Stopping Val TSS)
├── results/                          # Output otomatis: tabel CSV, grafik PNG (300 DPI), bobot .pt
├── docs/                             # Tempat menyimpan laporan IEEE PDF & slide presentasi
├── DATASET.md                        # Dokumentasi lengkap dataset, statistik distribusi, & preprocessing
├── PAPER_TO_CODE.md                  # Peta lengkap paper -> kode (wajib Tugas Besar)
├── requirements.txt                  # Dependensi Python
├── .gitignore
└── README.md
```

---

## Cara Menjalankan di Google Colab (Direkomendasikan — GPU L4)

### Opsi A — Notebook Standalone *Run-and-Go* (Tanpa Setup Tambahan)
[![Open In Colab (L4 Run-and-Go)](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IcniP/Tubes-Deeplearning/blob/main/notebooks/02_SolarFlareNet_Colab_L4_RunAndGo.ipynb)

1. Buka [notebooks/02_SolarFlareNet_Colab_L4_RunAndGo.ipynb](notebooks/02_SolarFlareNet_Colab_L4_RunAndGo.ipynb) di Google Colab (atau langsung unggah file `.ipynb` tersebut ke Colab tanpa perlu clone repositori).
2. Aktifkan akselerator **L4 GPU** lewat **Runtime -> Change runtime type -> L4 GPU**.
3. Klik **Runtime -> Run all** — seluruh kode model/pipeline sudah tertanam di dalam notebook, otomatis mengunduh **dataset resmi SolarFlareNet 2023 (12-menit, 2010–2022)** dari mirror resmi `ccsc-tools/SolarFlareNet` / NJIT SolarDB (dengan opsi fallback NJIT 2019), menerapkan filter kualitas halaman 6 paper + *zero-padding* celah tengah, menjalankan **10-Fold AR-Grouped Cross-Validation**, mengaktifkan **BF16 + TF32**, dan mengemas hasil akhir ke arsip `.zip`.

### Opsi B — Notebook Modular (Mengimpor `src/` dari GitHub)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IcniP/Tubes-Deeplearning/blob/main/notebooks/01_SolarFlareNet_Reimplementation_and_Experiments.ipynb)

1. Klik tombol **Open in Colab** di atas (atau buka `notebooks/01_SolarFlareNet_Reimplementation_and_Experiments.ipynb` di Google Colab).
2. Aktifkan akselerator **L4 GPU** melalui menu **Runtime -> Change runtime type -> L4 GPU** (notebook otomatis mengaktifkan akselerasi **BF16 + TF32** serta `DataLoader` multi-worker khusus L4).
3. *(Opsional)* Jika ingin menyimpan repositori, dataset, dan folder `results/` secara permanen di Google Drive, ubah `USE_GOOGLE_DRIVE = True` pada sel Setup (Bagian 1).
4. Klik **Runtime -> Run all**:
   - Sel Bagian 1 akan otomatis meng-clone repositori GitHub (`src/`), memeriksa paket yang dibutuhkan tanpa menimpa PyTorch CUDA bawaan Colab, dan mengunduh serta mengekstrak dataset NJIT (`C`, `M`, `M5`) secara otomatis ke `data/raw/`.
   - Jika server NJIT sedang tidak dapat diakses, sel akan otomatis menampilkan dialog unggah `.zip` (`C.zip`, `M.zip`, `M5.zip`) dari Colab.
   - Sel Bagian 8 di bagian akhir otomatis mengemas seluruh hasil di `results/` ke `solarflarenet_results.zip` dan mengunduhnya (atau menyalinnya ke Google Drive).

### Opsi C — Notebook 03: Bobot Data Imbalance (*Class Weighting*) & Visualisasi Preprocessing (Dataset NJIT `LSTMpredict`)
[![Open In Colab (NB03 ClassWeight)](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IcniP/Tubes-Deeplearning/blob/main/notebooks/03_SolarFlareNet_Imbalance_ClassWeight_and_Preprocessing.ipynb)

1. Buka [notebooks/03_SolarFlareNet_Imbalance_ClassWeight_and_Preprocessing.ipynb](notebooks/03_SolarFlareNet_Imbalance_ClassWeight_and_Preprocessing.ipynb) di Google Colab atau VS Code Lokal (100% *self-contained*, tanpa ketergantungan folder `src/`).
2. Otomatis mengunduh dataset resmi **`https://web.njit.edu/~wangj/LSTMpredict/`** (`C.zip`, `M.zip`, `M5.zip`), menampilkan **DataFrame & visualisasi Seaborn/Matplotlib** sebelum vs sesudah preprocessing, serta menguji konfigurasi **Bobot Kelas (*Class Weighting*)** pada `SolarFlareNet`.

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
1. Buka `notebooks/01_SolarFlareNet_Reimplementation_and_Experiments.ipynb`.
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

## Daftar Luaran Tugas Besar (IF25-40401)
- [x] Reimplementasi model & pipeline data sesuai paper (`src/`, `notebooks/`)
- [x] Peta paper ke kode (`PAPER_TO_CODE.md`)
- [x] 3 Eksperimen tambahan & Ablation Study
- [ ] Jalankan notebook penuh & simpan hasil di `results/`
- [ ] Push ke GitHub & buat release tag `v1.0`
- [ ] Laporan teknis format IEEE (4–6 halaman) di `docs/`
- [ ] Slide presentasi (15 menit) & video penjelasan YouTube
