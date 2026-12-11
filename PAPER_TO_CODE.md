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

## 4. Metrik Evaluasi & Angka Target Resmi pada Paper

Seluruh angka target berikut diambil langsung dari **Abduallah et al. (2023)** (*Scientific Reports*, 13:13665) dan dipetakan ke konstanta acuan di kode:
- **Modul `src/`:** `PAPER_TARGETS_24H`, `PAPER_PROB_TARGETS_24H`, `LIU2019_TARGETS_24H` (`src/config.py`) serta `compute_deterministic_metrics()`, `compute_probabilistic_metrics()`, `compute_achievement_ratio()` (`src/metrics.py`).
- **Notebook Colab L4 Mandiri (`notebooks/02_SolarFlareNet_Colab_L4_RunAndGo.ipynb`):** `PAPER_2023_DETERMINISTIC_TARGETS`, `PAPER_2023_PROBABILISTIC_TARGETS`, `LIU_2019_REFERENCE_TARGETS` serta `evaluate_classification_scores()`, `evaluate_brier_scores()`, `compute_paper_attainment()`.

### 4.1 Definisi Metrik pada Paper (Persamaan 1–7)

| Metrik | Persamaan pada Paper | Rentang & Arah Terbaik | Fungsi di Kode |
| :--- | :--- | :--- | :--- |
| **Recall (TPR)** | $\text{Recall} = \frac{\text{TP}}{\text{TP} + \text{FN}}$ (Eq. 1) | $[0, 1]$, makin tinggi makin baik | `compute_deterministic_metrics()` / `evaluate_classification_scores()` |
| **Precision** | $\text{Precision} = \frac{\text{TP}}{\text{TP} + \text{FP}}$ (Eq. 2) | $[0, 1]$, makin tinggi makin baik | `compute_deterministic_metrics()` / `evaluate_classification_scores()` |
| **Accuracy (ACC)** | $\text{ACC} = \frac{\text{TP} + \text{TN}}{\text{TP} + \text{FP} + \text{TN} + \text{FN}}$ (Eq. 3) | $[0, 1]$, makin tinggi makin baik | `compute_deterministic_metrics()` / `evaluate_classification_scores()` |
| **Balanced Accuracy (BACC)** | $\text{BACC} = \frac{1}{2}\left(\frac{\text{TP}}{\text{TP} + \text{FN}} + \frac{\text{TN}}{\text{TN} + \text{FP}}\right)$ (Eq. 4) | $[0, 1]$, makin tinggi makin baik | `compute_deterministic_metrics()` / `evaluate_classification_scores()` |
| **True Skill Statistics (TSS)** | $\text{TSS} = \frac{\text{TP}}{\text{TP} + \text{FN}} - \frac{\text{FP}}{\text{FP} + \text{TN}}$ (Eq. 5) | $[-1, 1]$, **metrik utama** ($1$ sempurna) | `compute_deterministic_metrics()` / `evaluate_classification_scores()` |
| **Brier Score (BS)** | $\text{BS} = \frac{1}{N}\sum_{i=1}^{N}(y_i - \hat{y}_i)^2$ (Eq. 6) | $[0, 1]$, mendekati **$0$** makin baik | `compute_probabilistic_metrics()` / `evaluate_brier_scores()` |
| **Brier Skill Score (BSS)** | $\text{BSS} = 1 - \frac{\text{BS}}{\frac{1}{N}\sum_{i=1}^{N}(y_i - \bar{y})^2}$ (Eq. 7) | $(-\infty, 1]$, mendekati **$1$** makin baik | `compute_probabilistic_metrics()` / `evaluate_brier_scores()` |

### 4.2 Target Metrik Deterministik 24-Jam — **Table 1 Paper** (10-Fold AR-Grouped CV)

| Metrik | Metode | Kelas $\ge$M5.0 | Kelas $\ge$M | Kelas $\ge$C | Ambang Capaian $\ge 90\%$ (SolarFlareNet) | Ambang Capaian $\ge 95\%$ (SolarFlareNet) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Recall** | **SolarFlareNet (Paper 2023)** | **0,853** | **0,842** | **0,891** | 0,768 / 0,758 / 0,802 | 0,810 / 0,800 / 0,846 |
| | Liu et al. (2019) *(pembanding NJIT)* | 0,960 | 0,885 | 0,773 | — | — |
| **Precision** | **SolarFlareNet (Paper 2023)** | **0,977** | **0,848** | **0,949** | 0,879 / 0,763 / 0,854 | 0,928 / 0,806 / 0,902 |
| | Liu et al. (2019) *(pembanding NJIT)* | 0,048 | 0,222 | 0,541 | — | — |
| **ACC** | **SolarFlareNet (Paper 2023)** | **0,964 (96,4%)** | **0,928 (92,8%)** | **0,915 (91,5%)** | 86,8% / 83,5% / 82,4% | 91,6% / 88,2% / 86,9% |
| | Liu et al. (2019) *(pembanding NJIT)* | 0,921 (92,1%) | 0,907 (90,7%) | 0,826 (82,6%) | — | — |
| **BACC** | **SolarFlareNet (Paper 2023)** | **0,926 (92,6%)** | **0,919 (91,9%)** | **0,917 (91,7%)** | 83,3% / 82,7% / 82,5% | 88,0% / 87,3% / 87,1% |
| | Liu et al. (2019) *(pembanding NJIT)* | 0,940 (94,0%) | 0,896 (89,6%) | 0,806 (80,6%) | — | — |
| **TSS** *(Utama)* | **SolarFlareNet (Paper 2023)** | **0,818** | **0,839** | **0,835** | 0,736 / 0,755 / 0,752 | 0,777 / 0,797 / 0,793 |
| | Liu et al. (2019) *(pembanding NJIT)* | 0,881 | 0,792 | 0,612 | — | — |

> **Catatan Sistem Operasional (Halaman 5 Paper):** Pada sistem web operasional *near real-time* SolarFlareNet (dibandingkan terhadap katalog GOES NCEI), akurasi aktual yang dilaporkan adalah **89%** (24-jam), **76%** (48-jam), dan **71%** (72-jam).

### 4.3 Target Metrik Deterministik 48-Jam & 72-Jam — **Table 2 Paper** *(Mean (Std))*

| Metrik | Horizon | Kelas $\ge$M5.0 | Kelas $\ge$M | Kelas $\ge$C |
| :--- | :---: | :---: | :---: | :---: |
| **Recall** | 48-jam | 0,739 (0,108) | 0,735 (0,089) | 0,722 (0,089) |
| | 72-jam | 0,717 (0,100) | 0,708 (0,078) | 0,702 (0,089) |
| **Precision** | 48-jam | 0,890 (0,210) | 0,823 (0,092) | 0,812 (0,072) |
| | 72-jam | 0,872 (0,045) | 0,812 (0,089) | 0,809 (0,051) |
| **ACC** | 48-jam | 0,923 (0,003) | 0,907 (0,007) | 0,896 (0,047) |
| | 72-jam | 0,906 (0,002) | 0,883 (0,005) | 0,863 (0,040) |
| **BACC** | 48-jam | 0,864 (0,054) | 0,857 (0,045) | 0,848 (0,040) |
| | 72-jam | 0,856 (0,039) | 0,843 (0,048) | 0,834 (0,029) |
| **TSS** | 48-jam | 0,736 (0,112) | 0,728 (0,090) | 0,719 (0,079) |
| | 72-jam | 0,729 (0,108) | 0,714 (0,095) | 0,709 (0,058) |

### 4.4 Target Metrik Probabilistik (Kalibrasi Isotonic Regression) — **Table 3 Paper** *(Mean (Std))*

| Horizon | Metrik | Metode | Kelas $\ge$M5.0 | Kelas $\ge$M | Kelas $\ge$C |
| :---: | :---: | :--- | :---: | :---: | :---: |
| **24-jam** | **BS** ($\downarrow$) | **SolarFlareNet (Calibrated)** | **0,226 (0,024)** | **0,244 (0,013)** | **0,285 (0,034)** |
| | | SolarFlareNet-C (Uncalibrated) | 0,263 (0,024) | 0,281 (0,050) | 0,313 (0,033) |
| | | Liu et al. (2019) | 0,090 (0,011) | 0,090 (0,009) | 0,133 (0,007) |
| **24-jam** | **BSS** ($\uparrow$) | **SolarFlareNet (Calibrated)** | **0,584 (0,022)** | **0,521 (0,042)** | **0,409 (0,062)** |
| | | SolarFlareNet-C (Uncalibrated) | 0,504 (0,026) | 0,491 (0,031) | 0,349 (0,055) |
| | | Liu et al. (2019) | $-21,576$ (2,956) | $-2,241$ (0,319) | 0,152 (0,047) |
| **48-jam** | **BS / BSS** | **SolarFlareNet (Calibrated)** | 0,272 / 0,569 | 0,312 / 0,524 | 0,361 / 0,502 |
| **72-jam** | **BS / BSS** | **SolarFlareNet (Calibrated)** | 0,313 / 0,549 | 0,327 / 0,524 | 0,344 / 0,501 |

### 4.5 Target TSS *Ablation Study* (24-Jam) — **Table 6 Paper** *(Mean (Std))*

| Varian Model | Kelas $\ge$M5.0 | Kelas $\ge$M | Kelas $\ge$C |
| :--- | :---: | :---: | :---: |
| **SolarFlareNet (Full)** | **0,818 (0,021)** | **0,839 (0,030)** | **0,835 (0,048)** |
| `SolarFlareNet-Conv` | 0,780 (0,036) | 0,759 (0,052) | 0,822 (0,023) |
| `SolarFlareNet-L` | 0,779 (0,022) | 0,737 (0,041) | 0,713 (0,039) |
| `SolarFlareNet-ConvL` | 0,742 (0,029) | 0,719 (0,041) | 0,728 (0,037) |
| `SolarFlareNet-T` | 0,716 (0,101) | 0,704 (0,093) | 0,712 (0,078) |

---

## 5. Pemetaan 3 Eksperimen Tambahan (Spesifikasi Tugas Besar)

| Eksperimen | Perubahan dari Baseline Paper | File & Fungsi Terkait | Tujuan / Hipotesis |
| :--- | :--- | :--- | :--- |
| **Eksperimen 1: Focal Loss** | Mengganti `CrossEntropyLoss` dengan `FocalLoss(gamma=2.0)` + `class_weights` | `src/trainer.py` (`FocalLoss`) | Memfokuskan pembelajaran pada sampel flare sulit di kelas sangat timpang (`>=M`, `>=M5.0`). |
| **Eksperimen 2: Feature Expansion (`all40`)** | Menggunakan seluruh 40 fitur (25 SHARP + 15 Flare History) vs 9 SHARP | `src/dataset.py` (`get_feature_columns(..., "all40")`) | Mengukur kontribusi informasi riwayat flare & parameter magnetik tambahan terhadap TSS & BSS. |
| **Eksperimen 3: `SolarFlareNet+` + Optimal TSS Threshold** | Multi-scale Conv1D (k=3, 5) + BiLSTM + Pre-LN Transformer + Attention Pooling + `CosineAnnealingLR` + Threshold Tuning pada Val Set | `src/models.py` (`SolarFlareNetPlus`), `src/metrics.py` (`find_optimal_tss_threshold()`) | Meningkatkan kapabilitas representasi temporal multi-skala dan memilih ambang keputusan optimal untuk TSS. |

---

## 6. Catatan Dataset & Skema Evaluasi (Edisi 2023 Resmi vs NJIT 2019)

Notebook **`02_SolarFlareNet_Colab_L4_RunAndGo.ipynb`** kini mendukung **kedua edisi dataset** melalui parameter `DATASET_EDITION`:
1. **Default — Dataset Resmi SolarFlareNet 2023 (`DATASET_EDITION = "solarflarenet_2023"`):**
   - Sumber resmi halaman 9 paper (`https://nature.njit.edu/solardb/solarflarenet` dan mirror GitHub `https://github.com/ccsc-tools/SolarFlareNet/tree/main/data`), periode **Mei 2010 – Desember 2022**, kadens **12 menit**, mendukung horizon **24 / 48 / 72 jam** (`training_data_{C,M,M5}_{H}.csv`, `testing_data_{C,M,M5}_{H}.csv`).
   - Menerapkan filter kualitas resmi halaman 6 paper (`±70°` meridian pusat via `CRVAL1`/`CRLN_OBS`, `|OBS_VR| <= 3500 m/s`, dan `QUALITY`), sisipan *zero-padding* sintetis pada celah waktu tengah *Active Region* setelah normalisasi Min-Max Eq. (8), serta **10-Fold AR-Grouped Cross-Validation penuh (`AR_CV_FOLDS = 10`)** berbasis `NOAA` *Active Region* (`overlap_AR == 0`).
2. **Pembanding / Fallback — Dataset NJIT `LSTMpredict` 2019 (`DATASET_EDITION = "njit_2019"`):**
   - Dipakai juga oleh notebook modular `01_SolarFlareNet_Reimplementation_and_Experiments.ipynb` (periode **Mei 2010 – Mei 2018**, kadens **1 jam**, ~155.739 sampel total).
   - Jika terdapat selisih angka saat menjalankan edisi 2019 dibanding **Table 1** Abduallah et al. (2023), faktor utamanya adalah perbedaan kadens (1 jam vs 12 menit), volume data (~3× lebih kecil), dan rasio positif kelas `>=C` (~20% vs ~52,9% di Table 5 paper). Oleh karena itu laporan tetap mencantumkan rujukan ganda (**Abduallah et al., 2023** dan **Liu et al., 2019**).
