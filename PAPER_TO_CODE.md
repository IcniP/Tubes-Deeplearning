# Peta Paper ke Kode (`PAPER_TO_CODE.md`)

Dokumen ini memetakan setiap konsep, persamaan matematika, arsitektur, dan protokol eksperimen pada paper referensi **SolarFlareNet** ke file, kelas, dan fungsi spesifik dalam repositori ini.

**Paper Utama:**
> Yasser Abduallah, Jason T. L. Wang, Haimin Wang, & Yan Xu (2023). *Operational prediction of solar flares using a transformer-based framework*. Scientific Reports, 13:13665. DOI: `10.1038/s41598-023-40884-1`

**Dataset Sumber (Grup Riset NJIT yang sama):**
> Hao Liu, Chang Liu, Jason T. L. Wang, & Haimin Wang (2019). *Predicting Solar Flares Using a Long Short-Term Memory Network*. ApJ, 877, 121. (`https://web.njit.edu/~wangj/LSTMpredict/`)

---

## 1. Pemetaan Bagian Metode & Persamaan Matematika

| Komponen / Persamaan pada Paper | Lokasi pada Paper | File Kode | Fungsi / Kelas | Catatan Implementasi |
| :--- | :--- | :--- | :--- | :--- |
| **9 Parameter Magnetik SHARP** (`TOTUSJH`, `TOTUSJZ`, `USFLUX`, `MEANALP`, `R_VALUE`, `TOTPOT`, `SAVNCPP`, `AREA_ACR`, `ABSNJZH`) | Methods – Data collection, **Table 4** (hal. 6) | `src/config.py` | `SHARP_9_FEATURES` | Diambil langsung dari 40 kolom fitur dataset NJIT (`C`, `M`, `M5`). |
| **Min-Max Normalization (Eq. 8)**: $q_i^k = \frac{p_i^k - \min_i}{\max_i - \min_i}$ | Methods – Data collection, **Eq. (8)** (hal. 6) | `src/dataset.py` | `minmax_normalize_splits()` | `min` dan `max` **hanya** dihitung pada training set, lalu diterapkan ke validation & test set untuk mencegah *data leakage*. |
| **Pemisahan berbasis Active Region (AR)** (tanpa AR yang sama di train & test) | Methods – Data labeling (hal. 7) | `src/dataset.py` & `notebooks/01_SolarFlareNet_Reimplementation_and_Experiments.ipynb` | `load_flare_splits()`, Sel EDA §3 | Verifikasi otomatis memastikan `overlap_NOAA = 0` antara Train, Val, dan Test. |
| **Time-Series Windowing ($m = 10$) + Zero-Padding** setelah normalisasi | Methods – Data labeling & Architecture (hal. 6–7) | `src/dataset.py` | `build_ar_sequences()` | Data diurutkan per `NOAA` AR berdasarkan `timestamp`. Jika riwayat awal AR $< 10$, ditambahkan *left zero-padding* setelah normalisasi. |
| **Gaussian White Noise (GWN) Augmentation** ($\mu = 0, \sigma = 5\%$ std fitur, hanya kelas minoritas saat training) | Methods – Data augmentation (hal. 7) | `src/dataset.py` | `apply_gwn_augmentation()` | Hanya diterapkan pada sampel `Positive` di `X_train`; langkah zero-padding di-mask agar tetap bernilai 0. Data `val` & `test` dibiarkan asli. |
| **Deterministic Metrics (Eq. 1–5)**: Recall, Precision, ACC, BACC, **TSS** | Results – Comparison, **Eq. (1)–(5)** (hal. 2) | `src/metrics.py` | `compute_deterministic_metrics()` | Threshold default `0.5` sesuai paper; TSS ($\text{TPR} - \text{FPR}$) dijadikan metrik utama & kriteria *early stopping*. |
| **Probabilistic Metrics (Eq. 6–7)**: Brier Score (BS) & Brier Skill Score (BSS) | Results – Probabilistic forecasting, **Eq. (6)–(7)** (hal. 4) | `src/metrics.py` | `compute_probabilistic_metrics()` | BS mendekati `0` semakin baik; BSS mendekati `1` semakin baik. |
| **Probability Calibration dengan Isotonic Regression** (`SolarFlareNet` vs `SolarFlareNet-C`) | Results – Probabilistic forecasting, **Table 3** (hal. 4) | `src/metrics.py` | `calibrate_probabilities_isotonic()` | `IsotonicRegression` di-fit pada probabilitas `validation set`, lalu mentransformasi probabilitas `test set`. |

---

## 2. Pemetaan Arsitektur **SolarFlareNet** (Figure 3, Halaman 7–8)

Aliran tensor dalam `src/models.py` (`SolarFlareNet.forward()`):

| Urutan Layer pada Figure 3 Paper | Implementasi PyTorch (`src/models.py`) | Dimensi Tensor `(B, L, C)` |
| :--- | :--- | :--- |
| Input time series $x_{t-m+1}, \dots, x_t$ ($m=10$) | `x` | `(B, 10, F)` ($F=9$ atau $40$) |
| `Batch Normalization` | `self.input_bn` (`SequenceBatchNorm`) | `(B, 10, F)` |
| `1D Convolutional Neural Network (Conv1D)` | `self.conv1d` (`Conv1d(F, d_model, k=3, pad=1)`) + `ReLU` | `(B, 10, d_model)` |
| `LSTM + Regularization` | `self.lstm` (`LSTM(d_model, d_model)`) + `Dropout` + L2 `weight_decay` pada `AdamW` | `(B, 10, d_model)` |
| `Batch Normalization` | `self.mid_bn` (`SequenceBatchNorm`) | `(B, 10, d_model)` |
| **4 × Transformer Encoder Block (TEB)**: `Dropout -> Multi-Head Attention (4 heads) -> BN -> Conv1D -> LSTM` | `self.tebs` (`nn.ModuleList` berisi 4 × `TransformerEncoderBlock`) | `(B, 10, d_model)` |
| Ekstraksi representasi waktu $t$ | `h[:, -1, :]` | `(B, d_model)` |
| `Dropout -> Dense -> Dropout -> Dense -> Softmax` | `self.head` (logits 2 kelas) + `torch.softmax(..., dim=-1)[:, 1]` saat inferensi | `(B, 2)` $\to$ `(B,)` probabilitas |

---

## 3. Pemetaan Ablation Study (Table 6, Halaman 8–9)

Dikonfigurasi melalui `build_model(variant=...)` di `src/models.py`:

| Varian di Table 6 Paper | Komponen yang Dihapus | Argumen `SolarFlareNet` |
| :--- | :--- | :--- |
| `SolarFlareNet` | Tidak ada (Model penuh) | `use_conv=True, use_lstm=True, num_tebs=4` |
| `SolarFlareNet-Conv` | Initial Conv1D (diganti proyeksi linear ke `d_model`) | `use_conv=False, use_lstm=True, num_tebs=4` |
| `SolarFlareNet-L` | Initial LSTM | `use_conv=True, use_lstm=False, num_tebs=4` |
| `SolarFlareNet-ConvL` | Initial Conv1D dan LSTM | `use_conv=False, use_lstm=False, num_tebs=4` |
| `SolarFlareNet-T` | Seluruh 4 Transformer Encoder Blocks | `use_conv=True, use_lstm=True, num_tebs=0` |

---

## 4. Pemetaan 3 Eksperimen Tambahan (Spesifikasi Tugas Besar)

| Eksperimen | Perubahan dari Baseline Paper | File & Fungsi Terkait | Tujuan / Hipotesis |
| :--- | :--- | :--- | :--- |
| **Eksperimen 1: Focal Loss** | Mengganti `CrossEntropyLoss` dengan `FocalLoss(gamma=2.0)` + `class_weights` | `src/trainer.py` (`FocalLoss`) | Memfokuskan pembelajaran pada sampel flare sulit di kelas sangat timpang (`>=M`, `>=M5.0`). |
| **Eksperimen 2: Feature Expansion (`all40`)** | Menggunakan seluruh 40 fitur (25 SHARP + 15 Flare History) vs 9 SHARP | `src/dataset.py` (`get_feature_columns(..., "all40")`) | Mengukur kontribusi informasi riwayat flare & parameter magnetik tambahan terhadap TSS & BSS. |
| **Eksperimen 3: `SolarFlareNet+` + Optimal TSS Threshold** | Multi-scale Conv1D (k=3, 5) + BiLSTM + Pre-LN Transformer + Attention Pooling + `CosineAnnealingLR` + Threshold Tuning pada Val Set | `src/models.py` (`SolarFlareNetPlus`), `src/metrics.py` (`find_optimal_tss_threshold()`) | Meningkatkan kapabilitas representasi temporal multi-skala dan memilih ambang keputusan optimal untuk TSS. |

---

## 5. Catatan Perbedaan Dataset (Penting untuk Analisis Selisih Laporan IEEE)

Jika terdapat selisih angka antara hasil reproduksi dan **Table 1** Abduallah et al. (2023), faktor utama yang dapat dijelaskan secara ilmiah:
1. **Rentang Tahun & Kadens Data**: Paper SolarFlareNet (2023) mengumpulkan data JSOC periode **Mei 2010 – Desember 2022** dengan kadens **12 menit**, sedangkan dataset publik NJIT (`LSTMpredict`, Liu et al. 2019) mencakup periode **Mei 2010 – Mei 2018** dengan kadens **1 jam** (~155.739 sampel total).
2. **Skema Evaluasi**: Notebook menggunakan split resmi bebas *AR-leakage* (`training.csv`, `validation.csv`, `testing.csv`) untuk efisiensi komputasi lokal/GPU, sementara paper menggunakan *10-fold cross-validation* per AR.
3. Oleh karena itu, notebook secara otomatis melaporkan **Capaian** terhadap kedua rujukan: **Abduallah et al. (2023)** (target arsitektur) dan **Liu et al. (2019)** (target pada dataset yang persis sama).
