# Peta Paper ke Kode (`PAPER_TO_CODE.md`)

Dokumen ini memetakan setiap konsep, persamaan matematika, arsitektur, prapemrosesan, strategi penanganan ketimpangan kelas (*class imbalance*), serta protokol eksperimen dari paper rujukan **SolarFlareNet** ke file, kelas, dan fungsi spesifik pada repositori ini — baik untuk **studi utama pada Notebook 03** maupun **tahap eksplorasi pendahuluan pada modul `src/` & arsip notebook**.

**Paper Landasan Arsitektur & Evaluasi:**
> Yasser Abduallah, Jason T. L. Wang, Haimin Wang, & Yan Xu (2023). *Operational prediction of solar flares using a transformer-based framework*. Scientific Reports, 13:13665. DOI: `10.1038/s41598-023-40884-1`

**Dataset Sumber (Grup Riset NJIT yang sama):**
> Hao Liu, Chang Liu, Jason T. L. Wang, & Haimin Wang (2019). *Predicting Solar Flares Using a Long Short-Term Memory Network*. ApJ, 877, 121. (`https://web.njit.edu/~wangj/LSTMpredict/`)

**Artefak Laporan & Presentasi Kelompok:**
- **Notebook Studi Utama (Aktif):** `notebooks/03_SolarFlareNet_Imbalance_ClassWeight_and_Preprocessing.ipynb` (15 sel kode berurutan, 8 tabel CSV + 12 grafik PNG di `results/`)
- **Laporan Teknis IEEE:** `docs/laporan_ieee/main.tex` & `docs/laporan_ieee/main.pdf`
- **Video Presentasi YouTube:** https://youtu.be/D01gt9CfbRE

---

## 1. Pemetaan Bagian Metode & Persamaan Matematika

| Komponen / Persamaan | Lokasi pada Paper | Studi Utama (`Notebook 03`) | Tahap Pendahuluan (`src/`) | Catatan Implementasi Aktual |
| :--- | :--- | :--- | :--- | :--- |
| **9 Parameter Magnetik SHARP** (`TOTUSJH`, `TOTUSJZ`, `USFLUX`, `MEANALP`, `R_VALUE`, `TOTPOT`, `SAVNCPP`, `AREA_ACR`, `ABSNJZH`) | Methods – Data collection, **Table 4** (hal. 6) | `SHARP_MAGNETIC_FEATURES`, `select_njit_features(..., "sharp9")` | `src/config.py` (`SHARP_9_FEATURES`) | Dipakai sebagai subset inspeksi EDA & visualisasi di NB03, serta fitur baseline di tahap pendahuluan. |
| **Seleksi Fitur Berperingkat `NJIT Top-K` (14 / 22 / 20)** + **Delta Temporal ($\Delta x_t$)** | Adaptasi dataset Liu et al. (2019), Fig. 5–7 | `NJIT_OPTIMAL_TOP_K`, `select_njit_features(..., "njit_top_k")`, `build_temporal_sequences()` | `src/dataset.py` (`get_feature_columns`) | NB03 memilih Top-14 (`>=C`), Top-22 (`>=M`), Top-20 (`>=M5.0`) lalu menambah kanal delta temporal *gap-aware* ($\Delta x_t = x_t - x_{t-1}$, dinolkan bila jeda $> 1{,}5$ jam), menghasilkan dimensi input akhir `28`, `44`, dan `40`. |
| **Min-Max Normalization (Eq. 8)** & **Pipeline Transformasi Non-Linear** | Methods – Data collection, **Eq. (8)** (hal. 6); Yeo & Johnson (2000) | `clean_and_minmax_scale_splits()` (`minmax`, `signed_log_minmax`, `yeo_johnson_minmax`) | `src/dataset.py` (`minmax_normalize_splits()`) | Seluruh statistik imputasi, kuantil pembatasan, skala median $s_j$, dan parameter transformasi di-*fit* **ketat hanya pada `training.csv`**, lalu diterapkan ke `validation.csv` & `testing.csv` (nol *data leakage*). |
| **Pemisahan Berbasis Active Region (`NOAA` AR)** | Methods – Data labeling (hal. 7) | `read_njit_splits()`, Sel EDA (`nb03_tabel_0_eda_distribusi_mentah.csv`) | `src/dataset.py` (`load_flare_splits()`) | Audit otomatis memastikan `690` AR Train, `179` AR Val, `388` AR Test dengan **`0 Overlap NOAA AR`** dan **`0 NaN / 0 Inf`**. |
| **Time-Series Windowing ($m = 10$) + Left Zero-Padding** | Methods – Data labeling & Architecture (hal. 6–7) | `parse_timestamps_to_hours()`, `build_temporal_sequences()` | `src/dataset.py` (`build_ar_sequences()`) | Diurutkan kronologis per pasangan `("NOAA", "HARP", timestamp)`; *left zero-padding* ditambahkan **setelah** normalisasi agar tidak menggeser statistik fitur. |
| **Gaussian White Noise (GWN) Augmentation** ($\mu = 0, \sigma = 5\%$ std fitur) + **Online Minibatch Noise** | Methods – Data augmentation (hal. 7) | `apply_controlled_gwn()` & *online noise* ($\sigma=0{,}015$) di `train_class_weighted_solarflarenet()` | `src/dataset.py` (`apply_gwn_augmentation()`) | NB03 menerapkan GWN terkendali (target rasio `pos:neg = 0,20`, batas `3,5×` positif awal; `>=C` tetap `18.266`, `>=M` `2.710→9.485`, `>=M5.0` `633→2.215`) + *online noise* `0,015` pada timestep non-padding; langkah zero-padding tetap di-*mask* bernilai `0`. |
| **Pembobotan Kelas (*Class Weighting*) & Focal Loss** | Adaptasi penanganan *imbalance* (Lin et al., 2017) | `compute_imbalance_class_weights()`, `ClassWeightedFocalLoss` ($\gamma=1{,}5$, `label_smoothing=0,02`) | `src/trainer.py` (`FocalLoss`, $\gamma=2{,}0$) | NB03 mengevaluasi 4 konfigurasi: `unweighted` ($w_+=1$), `inverse_balanced` ($\min(r, 15)$), `power_balanced` ($\min(r^{0,65}, 15)$), dan `Power-Balanced Focal + GWN` (utama). Skema `effective_number` diinspeksi pada Tabel 2 (`max_weight_cap=20`). |
| **Seleksi Checkpoint, Warmup, LR Decay & Rollback** | Protokol optimasi adaptasi NB03 | `ImbalanceModelConfig`, `train_class_weighted_solarflarenet()` | `src/trainer.py` (`train_model()`) | NB03 menggunakan `AdamW` (`lr=1.2e-3`, `weight_decay=5e-4`, `batch=256`, `warmup=3`, grad-clip `1,0`, `seed=42`) dengan skor komposit validasi $S_{\text{model}} = 0{,}55\,\text{TSS} + 0{,}20\,\text{ACC} + 0{,}25\,\text{AUC}$ (ambang mentah `0,5`) serta *rollback* ke bobot terbaik saat LR turun. |
| **Deterministic Metrics (Eq. 1–5)**: Recall, Precision, ACC, BACC, **TSS** | Results – Comparison, **Eq. (1)–(5)** (hal. 2) | `compute_binary_metrics()`, `attainment_status()` | `src/metrics.py` (`compute_deterministic_metrics()`) | Melaporkan Recall, Precision, ACC, BACC, TSS, dan confusion matrix lengkap pada data uji. |
| **Probabilistic Metrics (Eq. 6–7)**: Brier Score (BS) & Brier Skill Score (BSS) | Results – Probabilistic forecasting, **Eq. (6)–(7)** (hal. 4) | `compute_brier_metrics()` | `src/metrics.py` (`compute_probabilistic_metrics()`) | BS mendekati `0` makin baik; BSS mendekati `1` makin baik terhadap klimatologi proporsi positif uji $\bar{y}$. |
| **Kalibrasi Isotonic Regression & Pemilihan Ambang $\tau$** | Results – Probabilistic forecasting, **Table 3** (hal. 4) | `IsotonicRegression` & `tune_threshold_on_validation()` di `train_class_weighted_solarflarenet()` | `src/metrics.py` (`calibrate_probabilities_isotonic()`, `find_optimal_tss_threshold()`) | Di NB03, `IsotonicRegression` di-*fit* pada probabilitas validasi; ambang $\tau \in [0{,}05, 0{,}90]$ (`171` titik) memaksimalkan $0{,}75\,\text{TSS} + 0{,}25\,\text{ACC}$ pada probabilitas validasi terkalibrasi ($\tau = 0{,}265$ untuk `>=C`, `0,060` untuk `>=M`, `0,050` untuk `>=M5.0`). |

---

## 2. Pemetaan Arsitektur **SolarFlareNet** (Figure 3, Halaman 7–8)

Tabel berikut memetakan aliran tensor dari arsitektur **Figure 3 Paper** ke implementasi **Tahap Utama (`Notebook 03`)** serta perbedaannya dengan **Tahap Pendahuluan (`src/models.py`)**:

| Urutan Layer pada Figure 3 Paper | Implementasi Studi Utama (`Notebook 03`: `SolarFlareNet`) | Implementasi Tahap Pendahuluan (`src/models.py`) | Dimensi Tensor `(B, L, C)` di NB03 |
| :--- | :--- | :--- | :--- |
| Input time series $x_{t-m+1}, \dots, x_t$ ($m=10$) | `x` (`NJIT Top-K` + $\Delta x_t$) | `x` (`SHARP-9` atau `all40`) | `(B, 10, F)` ($F \in \{28, 44, 40\}$) |
| `Batch Normalization` | `self.input_bn` (`SequenceBatchNorm1d(F)`) | `self.input_bn` (`SequenceBatchNorm(F)`) | `(B, 10, F)` |
| `1D Convolutional Neural Network (Conv1D)` | `self.conv1d(F, 32, k=3, pad=1)` + **`GELU`** | `self.conv1d(F, 64, k=3, pad=1)` + `ReLU` | `(B, 10, 32)` |
| `LSTM + Regularization` + `Batch Normalization` | `self.lstm(32, 32)` + `Dropout(0.25)` + **residual `h + lstm_drop(l_out)`** + `self.mid_bn` | `self.lstm(64, 64)` + `Dropout` + `self.mid_bn` (tanpa residual awal) | `(B, 10, 32)` |
| **4 × Transformer Encoder Block (TEB)** | `self.tebs` (4 × `FlareTransformerBlock`: `Dropout -> MHA(4 heads) + Res -> BN1 -> Conv1D(k=3) + GELU -> LSTM + Dropout + Res -> BN2`) | `self.tebs` (4 × `TransformerEncoderBlock`, `d_model=64`, `ReLU`) | `(B, 10, 32)` |
| Ekstraksi representasi temporal | **Concat timestep terakhir & rerata temporal:** `torch.cat([h[:, -1, :], h.mean(dim=1)], dim=-1)` | Timestep terakhir saja: `h[:, -1, :]` | `(B, 64)` |
| `Dropout -> Dense -> Dropout -> Dense -> Softmax` | `self.head`: `Dropout(0.25) -> Linear(64, 32) -> GELU -> Dropout(0.25) -> Linear(32, 2)` + `Softmax` saat inferensi | `self.head`: `Dropout -> Linear(64, 32) -> ReLU -> Dropout -> Linear(32, 2)` | `(B, 2)` $\to$ `(B,)` probabilitas |

> **Catatan Implementasi NB03:** Agregasi `h.mean(dim=1)` di `SolarFlareNet.forward()` belum menerapkan *masked pooling* terhadap posisi awal *left zero-padding*, dan perbedaan `embed_dim` (`32` vs `64`), aktivasi (`GELU` vs `ReLU`), serta residual awal dicatat secara eksplisit dalam laporan IEEE (`docs/laporan_ieee/main.tex` §III-D).

---

## 3. Pemetaan Ablation Study (Table 6, Halaman 8–9 — Tahap Pendahuluan)

Dikonfigurasi melalui `build_model(variant=...)` di `src/models.py` (dijalankan pada arsip eksplorasi `notebooks/arsip/01_SolarFlareNet_Reimplementation_and_Experiments.ipynb`):

| Varian di Table 6 Paper | Komponen yang Dihapus | Argumen `SolarFlareNet` (`src/models.py`) |
| :--- | :--- | :--- |
| `SolarFlareNet` | Tidak ada (Model penuh) | `use_conv=True, use_lstm=True, num_tebs=4` |
| `SolarFlareNet-Conv` | Initial Conv1D (diganti proyeksi linear ke `d_model`) | `use_conv=False, use_lstm=True, num_tebs=4` |
| `SolarFlareNet-L` | Initial LSTM | `use_conv=True, use_lstm=False, num_tebs=4` |
| `SolarFlareNet-ConvL` | Initial Conv1D dan LSTM | `use_conv=False, use_lstm=False, num_tebs=4` |
| `SolarFlareNet-T` | Seluruh 4 Transformer Encoder Blocks | `use_conv=True, use_lstm=True, num_tebs=0` |

---

## 4. Metrik Evaluasi & Angka Target Resmi pada Paper

Seluruh angka acuan berikut diambil langsung dari **Abduallah et al. (2023)** (*Scientific Reports*, 13:13665) dan **Liu et al. (2019)** (*ApJ*, 877:121), lalu dipetakan ke konstanta di kode:
- **Notebook 03 (Studi Utama):** `PAPER_2023_TARGETS_24H`, `PAPER_2023_PROB_TARGETS_24H`, `LIU_2019_NJIT_TARGETS_24H`, serta fungsi `compute_binary_metrics()`, `compute_brier_metrics()`, `attainment_status()`.
- **Modul `src/` (Tahap Pendahuluan):** `PAPER_TARGETS_24H`, `PAPER_PROB_TARGETS_24H`, `LIU2019_TARGETS_24H` (`src/config.py`) serta `compute_deterministic_metrics()`, `compute_probabilistic_metrics()`, `compute_achievement_ratio()` (`src/metrics.py`).
- **Arsip Notebook 02:** `PAPER_2023_DETERMINISTIC_TARGETS`, `PAPER_2023_PROBABILISTIC_TARGETS`, `LIU_2019_REFERENCE_TARGETS`.

### 4.1 Definisi Metrik pada Paper (Persamaan 1–7)

| Metrik | Persamaan pada Paper | Rentang & Arah Terbaik | Fungsi di NB03 / `src/` |
| :--- | :--- | :--- | :--- |
| **Recall (TPR)** | $\text{Recall} = \frac{\text{TP}}{\text{TP} + \text{FN}}$ (Eq. 1) | $[0, 1]$, makin tinggi makin baik | `compute_binary_metrics()` / `compute_deterministic_metrics()` |
| **Precision** | $\text{Precision} = \frac{\text{TP}}{\text{TP} + \text{FP}}$ (Eq. 2) | $[0, 1]$, makin tinggi makin baik | `compute_binary_metrics()` / `compute_deterministic_metrics()` |
| **Accuracy (ACC)** | $\text{ACC} = \frac{\text{TP} + \text{TN}}{\text{TP} + \text{FP} + \text{TN} + \text{FN}}$ (Eq. 3) | $[0, 1]$, makin tinggi makin baik | `compute_binary_metrics()` / `compute_deterministic_metrics()` |
| **Balanced Accuracy (BACC)** | $\text{BACC} = \frac{1}{2}\left(\frac{\text{TP}}{\text{TP} + \text{FN}} + \frac{\text{TN}}{\text{TN} + \text{FP}}\right)$ (Eq. 4) | $[0, 1]$, makin tinggi makin baik | `compute_binary_metrics()` / `compute_deterministic_metrics()` |
| **True Skill Statistics (TSS)** | $\text{TSS} = \frac{\text{TP}}{\text{TP} + \text{FN}} - \frac{\text{FP}}{\text{FP} + \text{TN}}$ (Eq. 5) | $[-1, 1]$, **metrik utama** ($1$ sempurna) | `compute_binary_metrics()` / `compute_deterministic_metrics()` |
| **Brier Score (BS)** | $\text{BS} = \frac{1}{N}\sum_{i=1}^{N}(y_i - \hat{y}_i)^2$ (Eq. 6) | $[0, 1]$, mendekati **$0$** makin baik | `compute_brier_metrics()` / `compute_probabilistic_metrics()` |
| **Brier Skill Score (BSS)** | $\text{BSS} = 1 - \frac{\text{BS}}{\frac{1}{N}\sum_{i=1}^{N}(y_i - \bar{y})^2}$ (Eq. 7) | $(-\infty, 1]$, mendekati **$1$** makin baik | `compute_brier_metrics()` / `compute_probabilistic_metrics()` |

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

## 5. Pemetaan Eksperimen Penelitian (Tahap Utama NB03 & Tahap Pendahuluan)

### 5.1 Studi Utama — **Notebook 03** (`notebooks/03_SolarFlareNet_Imbalance_ClassWeight_and_Preprocessing.ipynb`)

Notebook 03 menjalankan **18 pelatihan terstruktur** (3 konfigurasi utama, 9 pembanding *Cross-Entropy* berbobot/tanpa bobot, dan 6 pembanding transformasi prapemrosesan) dengan keluaran lengkap di `results/`:

| Kelompok Eksperimen NB03 | Perubahan / Konfigurasi yang Diuji | Fungsi / Sel Kode NB03 | Artefak Hasil (`results/`) | Ringkasan Temuan Aktual (`testing.csv`) |
| :--- | :--- | :--- | :--- | :--- |
| **Audit EDA & Visualisasi Prapemrosesan** | Audit distribusi kelas, `0 Overlap NOAA AR`, korelasi SHARP-9, boxplot sebelum/sesudah normalisasi, & sekuens $m=10$ + GWN | `read_njit_splits()`, `clean_and_minmax_scale_splits()`, `compute_iqr_outlier_pct()`, Sel 6–14 | `nb03_tabel_0_*.csv`, `nb03_tabel_1_*.csv`, `nb03_tabel_1b_*.csv`, `nb03_fig1–fig5*.png` | Rasio `Neg:Pos` uji mencapai `4,12:1` (`>=C`), `33,97:1` (`>=M`), `247,27:1` (`>=M5.0`); `Signed Log1p` & `Yeo-Johnson` menurunkan *skewness* SHARP-9 secara tajam (mis. `TOTUSJZ` `3,599 → 1,142 → -0,005`). |
| **Konfigurasi Utama (F) + Kalibrasi Isotonic** | `NJIT Top-K` + $\Delta x_t$ (`28/44/40` fitur), `signed_log_minmax`, `Power-Balanced Focal` ($\alpha=0{,}65, \gamma=1{,}5$) + GWN moderat (`max_epochs=200, patience=16`) + `IsotonicRegression` | `ImbalanceModelConfig`, `prepare_imbalance_dataloaders()`, `train_class_weighted_solarflarenet()`, Sel 18–20 | `nb03_tabel_3_*.csv`, `nb03_tabel_4_*.csv`, `nb03_fig7*.png`, `nb03_fig8*.png` | TSS: **`0,6091`** (`>=C`, `τ=0,265`), **`0,7124`** (`>=M`, `τ=0,060`), **`0,5823`** (`>=M5.0`, `τ=0,050`). Kalibrasi isotonic memperbaiki BS (`0,1356→0,0959`, `0,0561→0,0208`, `0,0165→0,0036`) dan membalik BSS jadi positif (`0,3897`, `0,2528`, `0,1001`). |
| **Studi RQ1 — Perbandingan Pembobotan Kelas** | Membandingkan 4 konfigurasi: `Unweighted CE (U)`, `Inverse-Balanced CE (I)`, `Power-Balanced CE (P)` (`max_epochs=80, patience=10`, tanpa GWN) vs `Power-Balanced Focal + GWN (F)` | `compute_imbalance_class_weights()`, Sel 15 & Sel 21 | `nb03_tabel_2_*.csv`, `nb03_tabel_5_*.csv`, `nb03_fig6*.png`, `nb03_fig9*.png` | Konfigurasi TSS terbaik berbeda per kelas: **F** terbaik pada `>=C` (`0,6091`) & `>=M5.0` (`0,5823`), sedangkan **I** terbaik pada `>=M` (`0,7634`, Recall `86,07%`). Pada `>=M5.0`, **I** dan **P** sama-sama terpotong di batas bobot `15` (`TSS=0,3732`). |
| **Studi RQ2 & RQ3 — Perbandingan Transformasi Non-Linear** | Membandingkan 3 *pipeline* sebelum `[0, 1]`: `Min-Max` (`0,5–99,5%`), `Signed Log1p + Min-Max` (`0,1–99,9%`), dan `Yeo-Johnson + Min-Max` (`[-4, 4]σ`, `max_epochs=120, patience=12`) | `clean_and_minmax_scale_splits()`, `TRANSFORM_CANDIDATES`, Sel 23 | `nb03_tabel_6_*.csv`, `nb03_fig4b*.png`, `nb03_fig4c*.png`, `nb03_fig10*.png` | `Signed Log1p` tertinggi di `>=C` (`TSS=0,6091`, `BSS=0,3897`); `Yeo-Johnson` tertinggi di `>=M` (`TSS=0,7464`, `BSS=0,3285`) dan `>=M5.0` (`TSS=0,5865`), namun pada `>=M5.0` precision (`11,40%` vs `17,50%`) dan BSS (`0,0661` vs `0,1154`) lebih rendah daripada `Min-Max` (*trade-off* diskriminasi vs kualitas probabilitas). |

### 5.2 Eksperimen Pendahuluan — **Modul `src/` & Arsip Notebook 01** (`notebooks/arsip/01_SolarFlareNet_Reimplementation_and_Experiments.ipynb`)

| Eksperimen Pendahuluan | Perubahan dari Baseline Paper | File & Fungsi Terkait | Tujuan / Hipotesis |
| :--- | :--- | :--- | :--- |
| **Eksperimen 1: Focal Loss** | Mengganti `CrossEntropyLoss` dengan `FocalLoss(gamma=2.0)` + `class_weights` | `src/trainer.py` (`FocalLoss`) | Memfokuskan pembelajaran pada sampel flare sulit di kelas sangat timpang (`>=M`, `>=M5.0`). |
| **Eksperimen 2: Feature Expansion (`all40`)** | Menggunakan seluruh 40 fitur (25 SHARP + 15 Flare History) vs 9 SHARP | `src/dataset.py` (`get_feature_columns(..., "all40")`) | Mengukur kontribusi informasi riwayat flare & parameter magnetik tambahan terhadap TSS & BSS. |
| **Eksperimen 3: `SolarFlareNet+` + Optimal TSS Threshold** | Multi-scale Conv1D (k=3, 5) + BiLSTM + Pre-LN Transformer + Attention Pooling + `CosineAnnealingLR` + Threshold Tuning pada Val Set | `src/models.py` (`SolarFlareNetPlus`), `src/metrics.py` (`find_optimal_tss_threshold()`) | Meningkatkan kapabilitas representasi temporal multi-skala dan memilih ambang keputusan optimal untuk TSS. |

---

## 6. Status Artefak, Dataset, & Keterlacakan Repositori

1. **Studi Utama Aktif — `notebooks/03_SolarFlareNet_Imbalance_ClassWeight_and_Preprocessing.ipynb`:**
   - Menggunakan **Dataset NJIT `LSTMpredict` (Liu et al., 2019)** (`https://web.njit.edu/~wangj/LSTMpredict/`, periode Mei 2010 – Mei 2018, kadens 1 jam, `84.577` latih / `26.473` validasi / `44.689` uji per tugas biner).
   - Seluruh 15 sel kode dieksekusi berurutan tanpa error; menghasilkan **8 tabel CSV** dan **12 grafik 300 DPI** di `results/` (serta paket arsip `solarflarenet_nb03_classweight_results.zip`) yang menjadi sumber empiris utama laporan IEEE di `docs/laporan_ieee/main.tex`.
2. **Tahap Eksplorasi Pendahuluan (Arsip) — `notebooks/arsip/01_SolarFlareNet_Reimplementation_and_Experiments.ipynb` & `src/`:**
   - Menyimpan keluaran arsip baseline SHARP-9, ablasi 4 varian pada `>=C`, serta 3 modifikasi awal (`Focal Loss`, `All-40`, `SolarFlareNet+`) yang dirangkum sebagai tahap pendahuluan dalam laporan IEEE.
3. **Implementasi Tambahan Dataset 2023 (Arsip, Belum Dieksekusi) — `notebooks/arsip/02_SolarFlareNet_Colab_L4_RunAndGo.ipynb`:**
   - Menyediakan jalur implementasi mandiri untuk **Dataset Resmi SolarFlareNet 2023** (Mei 2010 – Desember 2022, kadens 12 menit, horizon 24/48/72 jam, filter kualitas hal. 6 paper, dan 10-Fold AR-Grouped CV), namun belum memiliki keluaran eksekusi tersimpan sehingga tidak diklaim sebagai hasil empiris dalam laporan IEEE.
4. **Catatan Perbedaan Protokol terhadap Paper 2023:**
   - Perbedaan angka antara hasil NJIT 2019 (`Notebook 03`) dengan **Table 1** Abduallah et al. (2023) terutama dipengaruhi oleh perbedaan kadens (1 jam vs 12 menit), volume data (~3× lebih kecil), dan proporsi positif alami kelas `>=C` (`21,6%` di Train NJIT vs `~52,9%` di Table 5 paper). Oleh karena itu laporan menggunakan hasil eksperimen sendiri sebagai dasar perbandingan konfigurasi dan memosisikan angka paper sebagai konteks teori.
