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
│   └── 01_SolarFlareNet_Reimplementation_and_Experiments.ipynb  # Notebook utama (VS Code / Colab)
├── src/
│   ├── __init__.py
│   ├── config.py                     # Konfigurasi eksperimen, daftar SHARP-9, target metrik paper
│   ├── dataset.py                    # Min-Max (Eq. 8), sequence m=10 + zero-padding, GWN augmentation
│   ├── models.py                     # SolarFlareNet (Fig. 3), 4 varian Ablation (Table 6), SolarFlareNet+
│   ├── metrics.py                    # Recall, Precision, ACC, BACC, TSS, BS, BSS, Isotonic Calibration
│   └── trainer.py                    # Training loop (GPU AMP, Focal/CE Loss, Early Stopping Val TSS)
├── results/                          # Output otomatis: tabel CSV, grafik PNG (300 DPI), bobot .pt
├── docs/                             # Tempat menyimpan laporan IEEE PDF & slide presentasi
├── PAPER_TO_CODE.md                  # Peta lengkap paper -> kode (wajib Tugas Besar)
├── requirements.txt                  # Dependensi Python
├── .gitignore
└── README.md
```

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
