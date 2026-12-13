# Inventaris penelitian repository

Commit: `f2ce154d7800500a0efd5001e653305c73b6c1ea`

## Ruang lingkup dan posisi penelitian

Inventaris ini memetakan penelitian empiris milik penulis berdasarkan kode, hasil tersimpan, tabel, dan dokumentasi repository. SolarFlareNet menjadi landasan rancangan hibrida Conv1D–LSTM–attention; Liu 2019 menjadi sumber dataset NJIT. Angka paper tidak perlu dijadikan target keberhasilan atau ukuran “persentase reproduksi” dalam naskah baru. Tidak ada training atau notebook yang dijalankan ulang dalam pemeriksaan ini.

### Status bukti pelaksanaan

| Tahap | Bukti yang tersedia | Status yang aman ditulis |
|---|---|---|
| Eksplorasi awal: notebook 01 | Tabel dan log tersimpan pada sel 6, 10, 14, 16 | Hasil eksplorasi arsip; provenance eksekusi belum lengkap |
| Studi lanjutan: notebook 03 | Lima belas sel kode dengan execution count 1–15, tanpa error tersimpan; delapan CSV | Hasil studi lanjutan tersimpan secara berurutan |
| Workflow notebook 02 | Kode untuk dataset 2023, 10-fold, dan horizon 24/48/72 jam | Seluruh 23 sel tanpa output; bukan hasil pengujian yang sudah terbukti tersimpan |

**Batas provenance notebook 01:** sel setup indeks 2 (execution count 5) menyimpan `ModuleNotFoundError: No module named 'src'`. Delapan sel kode berikutnya memiliki output lama tetapi execution count kosong. Ini tidak membuktikan fabrikasi atau membuat nilai cache otomatis salah, tetapi mencegah klaim bahwa file notebook yang tersimpan merupakan satu eksekusi lengkap yang berhasil. Semua hasil tahap awal harus diberi label hasil eksplorasi yang diarsipkan dan dipisahkan dari hasil utama notebook 03.

Indeks sel dan output dalam dokumen ini dimulai dari nol. JSON pendamping memuat tabel yang diekstrak langsung, output teks, status error, dan lokasi bukti.

## Tahap 1 — Eksplorasi arsitektur, loss, dan fitur

Sumber: `notebooks/arsip/01_SolarFlareNet_Reimplementation_and_Experiments.ipynb` dan modul `src/`.

Pengaturan sel 4: seed 42, batch 512, embedding 64, maksimum 12 epoch, early stopping patience 4, learning rate 0,0015. Pipeline memakai Min-Max berdasarkan training, clipping ke [-0,5; 1,5], urutan 10 pengamatan per NOAA, augmentasi positif GWN dengan simpangan baku 5% dari simpangan baku fitur sampai kelas training 1:1, CE atau focal gamma 2, dan isotonic pada validation. Bobot kelas dihitung setelah augmentasi: ketika tepat seimbang, kedua bobot efektif sama. Best epoch dipilih berdasarkan TSS validation dengan threshold mentah 0,5.

Tabel deterministik tahap 1 memakai probabilitas mentah, dengan threshold 0,5 kecuali SolarFlareNet+ yang menala threshold pada validation. BS/BSS terkalibrasi dihitung dari probabilitas hasil isotonic. SolarFlareNet+ juga mengubah arsitektur, fitur, loss, scheduler, dan threshold sekaligus, sehingga bukan isolasi pengaruh satu komponen.

Pertanyaan eksplorasi yang memiliki output tersimpan:

1. Baseline SHARP-9 pada tiga ambang flare.
2. Empat penghapusan komponen pada kelas C.
3. Focal loss pada SHARP-9.
4. Perluasan fitur menjadi seluruh 40 kolom.
5. SolarFlareNet+: multiscale Conv1D, BiLSTM, transformer pre-LN, attention pooling, focal, cosine scheduler, dan threshold validation.

### Tampilan ringkas untuk naskah utama

| Configuration | >=C TSS | >=C BSS | >=M TSS | >=M BSS | >=M5 TSS | >=M5 BSS |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline (SolarFlareNet + SHARP-9 + CE) | 0.4907 | 0.2823 | 0.6275 | 0.2591 | 0.4796 | -0.0123 |
| Exp 1: Focal Loss (SHARP-9) | 0.5313 | 0.295 | 0.5016 | 0.1453 | 0.4073 | 0.0651 |
| Exp 2: Feature Expansion (All-40 + CE) | 0.5164 | 0.3126 | 0.4044 | 0.0975 | 0.1656 | 0.0137 |
| Exp 3: SolarFlareNet+ (All-40 + Focal + OptThr) | 0.5313 | 0.3343 | 0.3763 | 0.0325 | 0.4896 | 0.0554 |

### stage1_dataset_distribution

Sumber: sel `6`, output `0`. Angka dari tabel HTML yang tersimpan; presisi mengikuti tampilan sumber. Kolom target paper disalin hanya untuk keutuhan inventaris sumber, bukan dianjurkan untuk narasi penelitian baru.

| Class | Split | Samples | Positive | Negative | Pos Ratio (%) | Unique NOAA AR | AR Leakage |
| --- | --- | --- | --- | --- | --- | --- | --- |
| >=C | Train | 84577 | 18266 | 66311 | 21.6 | 690 | 0 |
| >=C | Val | 26473 | 7055 | 19418 | 26.65 | 179 | 0 |
| >=C | Test | 44689 | 8732 | 35957 | 19.54 | 388 | 0 |
| >=M | Train | 84577 | 2710 | 81867 | 3.2 | 690 | 0 |
| >=M | Val | 26473 | 1347 | 25126 | 5.09 | 179 | 0 |
| >=M | Test | 44689 | 1278 | 43411 | 2.86 | 388 | 0 |
| >=M5 | Train | 84577 | 633 | 83944 | 0.75 | 690 | 0 |
| >=M5 | Val | 26473 | 292 | 26181 | 1.1 | 179 | 0 |
| >=M5 | Test | 44689 | 180 | 44509 | 0.4 | 388 | 0 |

### stage1_baseline_deterministic

Sumber: sel `10`, output `16`. Angka dari tabel HTML yang tersimpan; presisi mengikuti tampilan sumber. Kolom target paper disalin hanya untuk keutuhan inventaris sumber, bukan dianjurkan untuk narasi penelitian baru.

| Class | Recall | Precision | ACC | BACC | TSS (Ours) | TSS (Paper 2023) | Capaian vs Paper (%) | Status Tugas Besar | TSS (Liu 2019) | Capaian vs Liu2019 (%) | Train Time (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| >=C | 0.6446 | 0.5041 | 0.8067 | 0.7453 | 0.4907 | 0.835 | 58.76 | Belum mencapai ambang (<90%) | 0.612 | 80.17 | 101.0 |
| >=M | 0.6737 | 0.3001 | 0.9457 | 0.8137 | 0.6275 | 0.839 | 74.79 | Belum mencapai ambang (<90%) | 0.792 | 79.22 | 76.9 |
| >=M5 | 0.5 | 0.0901 | 0.9776 | 0.7398 | 0.4796 | 0.818 | 58.63 | Belum mencapai ambang (<90%) | 0.881 | 54.44 | 78.6 |

### stage1_baseline_probabilistic

Sumber: sel `10`, output `18`. Angka dari tabel HTML yang tersimpan; presisi mengikuti tampilan sumber. Kolom target paper disalin hanya untuk keutuhan inventaris sumber, bukan dianjurkan untuk narasi penelitian baru.

| Class | BS (Uncal / -C) | BS (Calibrated) | BS (Paper) | BSS (Uncal / -C) | BSS (Calibrated) | BSS (Paper) |
| --- | --- | --- | --- | --- | --- | --- |
| >=C | 0.1432 | 0.1128 | 0.285 | 0.0891 | 0.2823 | 0.409 |
| >=M | 0.0447 | 0.0206 | 0.244 | -0.6078 | 0.2591 | 0.521 |
| >=M5 | 0.02 | 0.0041 | 0.226 | -3.9853 | -0.0123 | 0.584 |

### stage1_ablation_C

Sumber: sel `14`, output `5`. Angka dari tabel HTML yang tersimpan; presisi mengikuti tampilan sumber. Kolom target paper disalin hanya untuk keutuhan inventaris sumber, bukan dianjurkan untuk narasi penelitian baru.

| Variant | Params | Recall | Precision | ACC | BACC | TSS | BS (Cal) | BSS (Cal) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SolarFlareNet | 289108 | 0.6446 | 0.5041 | 0.8067 | 0.7453 | 0.4907 | 0.1128 | 0.2823 |
| SolarFlareNet-Conv | 287956 | 0.632 | 0.5971 | 0.8448 | 0.7642 | 0.5285 | 0.1055 | 0.3289 |
| SolarFlareNet-L | 255828 | 0.744 | 0.4819 | 0.7937 | 0.7749 | 0.5498 | 0.1061 | 0.3254 |
| SolarFlareNet-ConvL | 254676 | 0.6152 | 0.597 | 0.8437 | 0.7572 | 0.5144 | 0.1052 | 0.3309 |
| SolarFlareNet-T | 39508 | 0.7309 | 0.4896 | 0.7985 | 0.7729 | 0.5458 | 0.1059 | 0.3265 |

### stage1_modification_experiments

Sumber: sel `16`, output `12`. Angka dari tabel HTML yang tersimpan; presisi mengikuti tampilan sumber. Kolom target paper disalin hanya untuk keutuhan inventaris sumber, bukan dianjurkan untuk narasi penelitian baru.

| Class | Experiment | Recall | Precision | ACC | BACC | TSS | BS (Cal) | BSS (Cal) | Threshold |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| >=C | Baseline (SolarFlareNet + SHARP-9 + CE) | 0.6446 | 0.5041 | 0.8067 | 0.7453 | 0.4907 | 0.1128 | 0.2823 | 0.5 |
| >=C | Exp 1: Focal Loss (SHARP-9) | 0.7242 | 0.4769 | 0.7909 | 0.7657 | 0.5313 | 0.1108 | 0.295 | 0.5 |
| >=C | Exp 2: Feature Expansion (All-40 + CE) | 0.6657 | 0.5199 | 0.8145 | 0.7582 | 0.5164 | 0.1081 | 0.3126 | 0.5 |
| >=C | Exp 3: SolarFlareNet+ (All-40 + Focal + OptThr) | 0.6578 | 0.558 | 0.8313 | 0.7656 | 0.5313 | 0.1047 | 0.3343 | 0.505 |
| >=M | Baseline (SolarFlareNet + SHARP-9 + CE) | 0.6737 | 0.3001 | 0.9457 | 0.8137 | 0.6275 | 0.0206 | 0.2591 | 0.5 |
| >=M | Exp 1: Focal Loss (SHARP-9) | 0.5493 | 0.2532 | 0.9408 | 0.7508 | 0.5016 | 0.0237 | 0.1453 | 0.5 |
| >=M | Exp 2: Feature Expansion (All-40 + CE) | 0.4421 | 0.2565 | 0.9474 | 0.7022 | 0.4044 | 0.0251 | 0.0975 | 0.5 |
| >=M | Exp 3: SolarFlareNet+ (All-40 + Focal + OptThr) | 0.4757 | 0.1235 | 0.8885 | 0.6882 | 0.3763 | 0.0269 | 0.0325 | 0.165 |
| >=M5 | Baseline (SolarFlareNet + SHARP-9 + CE) | 0.5 | 0.0901 | 0.9776 | 0.7398 | 0.4796 | 0.0041 | -0.0123 | 0.5 |
| >=M5 | Exp 1: Focal Loss (SHARP-9) | 0.4222 | 0.1028 | 0.9828 | 0.7037 | 0.4073 | 0.0038 | 0.0651 | 0.5 |
| >=M5 | Exp 2: Feature Expansion (All-40 + CE) | 0.1722 | 0.0954 | 0.9901 | 0.5828 | 0.1656 | 0.004 | 0.0137 | 0.5 |
| >=M5 | Exp 3: SolarFlareNet+ (All-40 + Focal + OptThr) | 0.5389 | 0.0424 | 0.9491 | 0.7448 | 0.4896 | 0.0038 | 0.0554 | 0.05 |

### Temuan tahap 1 yang perlu diwakili dalam naskah

- Pada C, focal meningkatkan TSS dari 0,4907 ke 0,5313; all-40 CE mencapai 0,5164; SolarFlareNet+ mencapai 0,5313.
- Pada M, baseline 0,6275 lebih tinggi daripada ketiga modifikasi 0,5016 / 0,4044 / 0,3763.
- Pada M5, focal 0,4073 dan all-40 CE 0,1656 lebih rendah daripada baseline 0,4796; SolarFlareNet+ 0,4896 sedikit lebih tinggi.
- Ablasi C: full 0,4907; tanpa Conv 0,5285; tanpa LSTM 0,5498; tanpa Conv dan LSTM 0,5144; tanpa TEB 0,5458. Pada hasil arsip ini, kompleksitas lebih tinggi tidak selalu memberikan skor lebih baik. Hasil tersebut tidak sendirinya membuktikan redundansi blok atau penyebab overfitting.
- Kalibrasi baseline menurunkan BS pada tiga kelas. BSS M5 membaik dari -3,9853 menjadi -0,0123, tetapi masih negatif. Jangan menyatakan bahwa setiap baseline setelah kalibrasi memiliki skill positif.

## Tahap 2 — Studi pembobotan kelas dan transformasi

Sumber: notebook 03 dan `results/nb03_tabel*.csv`.

Tiga tugas memakai 14/22/20 fitur dasar menurut urutan kolom NJIT dan delta temporal, sehingga dimensi input 28/44/40. Model memakai embedding 32, GELU, empat head, empat blok, residual, dan concatenation hidden state terakhir dengan rerata temporal. Focal gamma 1,5; label smoothing 0,02. Setelan utama: maksimum 200 epoch / patience 16; perbandingan CE: 80 / 10; transformasi alternatif: 120 / 12. Patience penurunan learning rate juga berbeda. Hasil transformasi dan hasil antartahap tidak merupakan ablasi yang menahan semua faktor lain tetap identik.

GWN offline moderat mempertahankan 18.266 positif C, menaikkan positif M dari 2.710 ke 9.485, dan M5 dari 633 ke 2.215. C sudah melebihi target rasio positif/negatif 0,2, sehingga tidak mendapat tambahan positif sintetis dari fungsi oversampling. Bobot loss dihitung setelah augmentasi.

Best epoch dipilih memakai skor validation 0,55 TSS + 0,20 ACC + 0,25 AUC; threshold dipilih dari probabilitas validation yang dikalibrasi dengan objektif 0,75 TSS + 0,25 ACC. Hal ini harus dijelaskan sebagai protokol penelitian yang benar-benar dipakai.

### nb03_tabel_0_eda_distribusi_mentah

Sumber: `results/nb03_tabel_0_eda_distribusi_mentah.csv`.

| Kelas | Split | Total Baris | Positif (Flare) | Negatif (Non-Flare) | Proporsi Positif (%) | Rasio Imbalance (Neg:Pos) | NOAA AR Unik | NaN / Inf | Overlap NOAA AR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| >=C | Train | 84577 | 18266 | 66311 | 21.6 | 3.63 | 690 | 0 / 0 | 0 |
| >=C | Validation | 26473 | 7055 | 19418 | 26.65 | 2.75 | 179 | 0 / 0 | 0 |
| >=C | Test | 44689 | 8732 | 35957 | 19.54 | 4.12 | 388 | 0 / 0 | 0 |
| >=M | Train | 84577 | 2710 | 81867 | 3.2 | 30.21 | 690 | 0 / 0 | 0 |
| >=M | Validation | 26473 | 1347 | 25126 | 5.09 | 18.65 | 179 | 0 / 0 | 0 |
| >=M | Test | 44689 | 1278 | 43411 | 2.86 | 33.97 | 388 | 0 / 0 | 0 |
| >=M5 | Train | 84577 | 633 | 83944 | 0.75 | 132.61 | 690 | 0 / 0 | 0 |
| >=M5 | Validation | 26473 | 292 | 26181 | 1.1 | 89.66 | 179 | 0 / 0 | 0 |
| >=M5 | Test | 44689 | 180 | 44509 | 0.4 | 247.27 | 388 | 0 / 0 | 0 |

### nb03_tabel_1_statistik_preprocessing_fitur

Sumber: `results/nb03_tabel_1_statistik_preprocessing_fitur.csv`.

| Fitur | Metode | Raw Min | Raw Mean | Raw Std | Raw Max | Scaled Min | Scaled Mean | Scaled Std | Scaled Max | Skew Sesudah |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TOTUSJH | minmax | 0.272 | 906.1595444624 | 959.3888259877 | 8901.315 | 0.0 | 0.16619882 | 0.1751043 | 1.0 | 2.0698368549 |
| TOTUSJZ | minmax | 0.002 | 107.1435332064 | 189.6983527422 | 2563.098 | 0.0 | 0.08607145 | 0.1391112 | 1.0 | 3.5993306637 |
| USFLUX | minmax | 0.068605 | 602.0933898714 | 592.0118274538 | 4832.481445 | 0.0 | 0.19819179 | 0.19654669 | 1.0 | 1.7457171679 |
| MEANALP | minmax | 138970000.0 | 18534013505.20827 | 18697300548.27611 | 167950000000.0 | 0.0 | 0.18915994 | 0.19159548 | 1.0 | 1.8372422457 |
| R_VALUE | minmax | 0.026 | 23.4399238564 | 15.5384420304 | 76.687 | 0.0 | 0.3608455 | 0.2454257 | 1.0 | 0.4317648709 |
| TOTPOT | minmax | 9951892000.0 | 18729006607259.92 | 19014200776206.973 | 211912100000000.0 | 0.0 | 0.18445513 | 0.18719277 | 1.0 | 1.8746445179 |
| SAVNCPP | minmax | 3.300907e+18 | 1.303264075e+22 | 1.315259267e+22 | 1.163147e+23 | 0.0 | 0.1841444 | 0.18449776 | 1.0 | 1.8319578171 |
| AREA_ACR | minmax | 564.0048 | 5974.3517894368 | 3996.7991984426 | 28047.57 | 0.0 | 0.250715 | 0.20575954 | 1.0 | 1.1218442917 |
| ABSNJZH | minmax | 75293570.0 | 4858154549604.698 | 7538660990854.195 | 99799830000000.0 | 0.0 | 0.09271501 | 0.13365482 | 1.0 | 3.633036375 |
| Cdec | minmax | 0.0 | 0.2417064095 | 0.6699989689 | 9.2748171819 | 0.0 | 0.054041322 | 0.14264444 | 1.0 | 3.9326241016 |
| Chis1d | minmax | 0.0 | 0.4779904702 | 1.3577797953 | 17.0 | 0.0 | 0.051780567 | 0.14018661 | 1.0 | 3.9573385715 |
| TOTBSQ | minmax | 4.608921e+19 | 1.938653248e+23 | 2.702284126e+23 | 2.608484e+24 | 0.0 | 0.122260265 | 0.16499971 | 1.0 | 2.5875620842 |
| Chis | minmax | 0.0 | 2.9965711718 | 6.4991347823 | 82.0 | 0.0 | 0.081350915 | 0.16618958 | 1.0 | 3.2482511997 |
| Edec | minmax | 0.0 | 0.0172340846 | 0.1020557892 | 5.4788440973 | 0.0 | 0.023132956 | 0.09840198 | 1.0 | 7.5390744209 |
| Xmax1d | minmax | 0.0 | 2.1367e-06 | 1.50478e-05 | 0.00054 | 0.0 | 0.0202852 | 0.093289174 | 1.0 | 8.1787862778 |

### nb03_tabel_1b_perbandingan_transformasi_nonlinear

Sumber: `results/nb03_tabel_1b_perbandingan_transformasi_nonlinear.csv`.

| Parameter SHARP | Skew (Min-Max) | Skew (Signed Log1p) | Skew (Yeo-Johnson) | Outlier Boxplot Min-Max (%) | Outlier Boxplot Log1p (%) | Outlier Boxplot Yeo-Johnson (%) |
| --- | --- | --- | --- | --- | --- | --- |
| TOTUSJH | 2.07 | 0.788 | -0.008 | 7.1 | 1.13 | 0.52 |
| TOTUSJZ | 3.599 | 1.142 | -0.005 | 9.89 | 2.4 | 0.29 |
| USFLUX | 1.746 | 0.693 | -0.018 | 5.98 | 0.38 | 0.2 |
| MEANALP | 1.837 | 0.729 | -0.017 | 6.29 | 0.68 | 0.27 |
| R_VALUE | 0.432 | -0.063 | -0.138 | 0.0 | 0.0 | 0.0 |
| TOTPOT | 1.875 | 0.725 | -0.014 | 6.65 | 0.76 | 0.39 |
| SAVNCPP | 1.832 | 0.678 | -0.019 | 6.32 | 0.66 | 0.37 |
| AREA_ACR | 1.122 | 0.468 | -0.01 | 1.98 | 0.0 | 0.0 |
| ABSNJZH | 3.633 | 1.25 | 0.003 | 9.5 | 3.28 | 1.38 |

### nb03_tabel_2_konfigurasi_bobot_imbalance

Sumber: `results/nb03_tabel_2_konfigurasi_bobot_imbalance.csv`.

| Kelas | Skema Bobot | Train Negatif | Train Positif | Rasio Neg:Pos | Bobot Negatif (w_0) | Bobot Positif (w_1) |
| --- | --- | --- | --- | --- | --- | --- |
| >=C | unweighted | 66311 | 18266 | 3.63 | 1.0 | 1.0 |
| >=C | power_balanced | 66311 | 18266 | 3.63 | 1.0 | 2.312 |
| >=C | effective_number | 66311 | 18266 | 3.63 | 1.0 | 1.0 |
| >=C | inverse_balanced | 66311 | 18266 | 3.63 | 1.0 | 3.63 |
| >=M | unweighted | 81867 | 2710 | 30.21 | 1.0 | 1.0 |
| >=M | power_balanced | 81867 | 2710 | 30.21 | 1.0 | 9.164 |
| >=M | effective_number | 81867 | 2710 | 30.21 | 1.0 | 1.347 |
| >=M | inverse_balanced | 81867 | 2710 | 30.21 | 1.0 | 20.0 |
| >=M5 | unweighted | 83944 | 633 | 132.61 | 1.0 | 1.0 |
| >=M5 | power_balanced | 83944 | 633 | 132.61 | 1.0 | 20.0 |
| >=M5 | effective_number | 83944 | 633 | 132.61 | 1.0 | 3.685 |
| >=M5 | inverse_balanced | 83944 | 633 | 132.61 | 1.0 | 20.0 |

### nb03_tabel_3_hasil_utama_class_weighted

Sumber: `results/nb03_tabel_3_hasil_utama_class_weighted.csv`.

| Kelas | Bobot [w0, w1] | ACC (%) | Target ACC Paper (%) | Capaian ACC (%) | BACC (%) | Capaian BACC (%) | Recall (%) | Precision (%) | TSS (Kita) | TSS (Paper 2023) | Capaian TSS vs 2023 (%) | TSS (Liu 2019 NJIT) | Capaian TSS vs Liu2019 (%) | Best Epoch | Threshold |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| >=C | [1.00, 2.31] | 81.37 | 91.5 | 88.93 | 80.46 | 87.74 | 78.95 | 51.52 | 0.6091 | 0.835 | 72.95 | 0.612 | 99.53 | 3 | 0.265 |
| >=M | [1.00, 4.06] | 90.36 | 92.8 | 97.37 | 85.62 | 93.17 | 80.59 | 20.23 | 0.7124 | 0.839 | 84.91 | 0.792 | 89.95 | 23 | 0.06 |
| >=M5 | [1.00, 10.62] | 98.08 | 96.4 | 101.74 | 79.12 | 85.44 | 60.0 | 12.08 | 0.5823 | 0.818 | 71.19 | 0.881 | 66.1 | 4 | 0.05 |

### nb03_tabel_4_probabilistik_isotonic

Sumber: `results/nb03_tabel_4_probabilistik_isotonic.csv`.

| Kelas | BS (Sebelum Kalibrasi) | BS (Sesudah Isotonic) | BS (Paper 2023) | BSS (Sebelum Kalibrasi) | BSS (Sesudah Isotonic) | BSS (Paper 2023) |
| --- | --- | --- | --- | --- | --- | --- |
| >=C | 0.1356 | 0.0959 | 0.285 | 0.1378 | 0.3897 | 0.409 |
| >=M | 0.0561 | 0.0208 | 0.244 | -1.0206 | 0.2528 | 0.521 |
| >=M5 | 0.0165 | 0.0036 | 0.226 | -3.1065 | 0.1001 | 0.584 |

### nb03_tabel_5_studi_perbandingan_bobot_imbalance

Sumber: `results/nb03_tabel_5_studi_perbandingan_bobot_imbalance.csv`.

| Kelas | Konfigurasi Bobot | w_pos | ACC (%) | BACC (%) | Recall (%) | Precision (%) | TSS | BSS (Cal) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| >=C | 1. Tanpa Bobot (Unweighted CE) | 1.0 | 81.68 | 74.35 | 62.33 | 52.63 | 0.4871 | 0.2839 |
| >=C | 2. Inverse-Balanced Weight (CE) | 3.63 | 83.08 | 80.37 | 75.92 | 54.85 | 0.6074 | 0.3892 |
| >=C | 3. Power-Balanced Weight (CE) | 2.31 | 80.91 | 80.36 | 79.45 | 50.74 | 0.6072 | 0.3906 |
| >=C | 4. Power-Balanced Focal + GWN (Utama) | 2.31 | 81.37 | 80.46 | 78.95 | 51.52 | 0.6091 | 0.3897 |
| >=M | 1. Tanpa Bobot (Unweighted CE) | 1.0 | 87.11 | 84.71 | 82.16 | 15.95 | 0.6942 | 0.2863 |
| >=M | 2. Inverse-Balanced Weight (CE) | 15.0 | 90.15 | 88.17 | 86.07 | 20.65 | 0.7634 | 0.2894 |
| >=M | 3. Power-Balanced Weight (CE) | 9.16 | 90.78 | 86.75 | 82.47 | 21.28 | 0.7349 | 0.3079 |
| >=M | 4. Power-Balanced Focal + GWN (Utama) | 4.06 | 90.36 | 85.62 | 80.59 | 20.23 | 0.7124 | 0.2528 |
| >=M5 | 1. Tanpa Bobot (Unweighted CE) | 1.0 | 98.47 | 75.72 | 52.78 | 13.69 | 0.5143 | -0.0131 |
| >=M5 | 2. Inverse-Balanced Weight (CE) | 15.0 | 98.74 | 68.66 | 38.33 | 13.24 | 0.3732 | 0.0731 |
| >=M5 | 3. Power-Balanced Weight (CE) | 15.0 | 98.74 | 68.66 | 38.33 | 13.24 | 0.3732 | 0.0731 |
| >=M5 | 4. Power-Balanced Focal + GWN (Utama) | 10.62 | 98.08 | 79.12 | 60.0 | 12.08 | 0.5823 | 0.1001 |

### nb03_tabel_6_eksperimen_transformasi_nonlinear

Sumber: `results/nb03_tabel_6_eksperimen_transformasi_nonlinear.csv`.

| Kelas | Metode Transformasi | ACC (%) | BACC (%) | Recall (%) | Precision (%) | TSS | BS (Cal) | BSS (Cal) | Best Epoch |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| >=C | 1. Min-Max Linear Biasa | 83.18 | 80.05 | 74.92 | 55.11 | 0.601 | 0.0993 | 0.3685 | 15 |
| >=C | 2. Signed Log1p + Min-Max | 81.37 | 80.46 | 78.95 | 51.52 | 0.6091 | 0.0959 | 0.3897 | 3 |
| >=C | 3. Yeo-Johnson + Min-Max | 79.58 | 80.26 | 81.38 | 48.65 | 0.6052 | 0.0967 | 0.385 | 10 |
| >=M | 1. Min-Max Linear Biasa | 89.22 | 87.27 | 85.21 | 19.04 | 0.7455 | 0.0197 | 0.2907 | 1 |
| >=M | 2. Signed Log1p + Min-Max | 90.36 | 85.62 | 80.59 | 20.23 | 0.7124 | 0.0208 | 0.2528 | 23 |
| >=M | 3. Yeo-Johnson + Min-Max | 89.23 | 87.32 | 85.29 | 19.08 | 0.7464 | 0.0187 | 0.3285 | 1 |
| >=M5 | 1. Min-Max Linear Biasa | 98.87 | 73.98 | 48.89 | 17.5 | 0.4796 | 0.0035 | 0.1154 | 1 |
| >=M5 | 2. Signed Log1p + Min-Max | 98.08 | 79.12 | 60.0 | 12.08 | 0.5823 | 0.0036 | 0.1001 | 4 |
| >=M5 | 3. Yeo-Johnson + Min-Max | 97.95 | 79.33 | 60.56 | 11.4 | 0.5865 | 0.0037 | 0.0661 | 11 |

### Temuan tahap 2 yang perlu diwakili dalam naskah

- C memperoleh TSS tertinggi 0,6091 pada konfigurasi utama; inverse CE 0,6074 dan power CE 0,6072 hampir sama. Selisih kecil belum diuji berulang.
- M memperoleh TSS tertinggi 0,7634 dengan inverse CE, lebih tinggi daripada focal utama 0,7124.
- M5: bobot inverse dan power sama-sama terpotong menjadi 15, sehingga keduanya identik secara bobot dan memperoleh TSS 0,3732; focal utama memperoleh 0,5823.
- Yeo-Johnson untuk M menghasilkan 0,7464, hanya 0,0009 di atas linear 0,7455. Signed log menghasilkan 0,7124.
- Yeo-Johnson untuk M5 meningkatkan TSS ke 0,5865, tetapi BSS 0,0661 lebih rendah daripada linear 0,1154 dan signed log 0,1001.
- Kalibrasi utama meningkatkan BSS C dari 0,1378 ke 0,3897; M dari -1,0206 ke 0,2528; M5 dari -3,1065 ke 0,1001.
- Precision utama M 20,23% dan M5 12,08% harus dibahas bersama recall 80,59% dan 60,00%. Selalu memprediksi negatif akan memperoleh ACC 97,14% pada M dan 99,60% pada M5, tetapi recall dan TSS nol. Karena itu, ACC tinggi pada kelas langka tidak cukup sebagai ukuran keberhasilan.

## Implementasi tersedia tanpa hasil tersimpan

Notebook 02 memiliki 23 sel, semua execution count kosong dan tidak ada output. Kodenya menyediakan pengunduhan data SolarFlareNet 2023, fallback NJIT 2019, filter kualitas, evaluasi holdout, outer 10-fold StratifiedGroupKFold berbasis NOAA dengan inner validation, horizon 24/48/72 jam, delta temporal, penanganan gap waktu, ablasi arsitektur, dan studi fitur. Tidak ada hasil 2023 / 10-fold / 48 jam / 72 jam yang dapat diklaim sebagai temuan penelitian tersimpan. Sebut sebagai implementasi untuk pengembangan berikutnya bila perlu.

## Pemetaan modul dan dokumentasi

| Artefak | Peran |
|---|---|
| `src/config.py` | Daftar SHARP-9 dan konfigurasi tahap 1; konstanta target paper bukan hasil empiris |
| `src/dataset.py` | Input split, Min-Max training, clipping, urutan 10, GWN hingga seimbang, DataLoader |
| `src/models.py` | Baseline hibrida, empat varian ablasi, dan SolarFlareNetPlus |
| `src/trainer.py` | CE/focal, AdamW, scheduler, gradient clipping 1, early stopping validation TSS, inference/calibration |
| `src/metrics.py` | ACC/BACC/recall/precision/TSS, BS/BSS, isotonic, threshold validation; rasio capaian tidak dibutuhkan dalam framing baru |
| `README.md` dan `PAPER_TO_CODE.md` | Dokumentasi implementasi yang masih berorientasi reproduksi dan sebagian path/checklist usang |
| `results/*.csv` | Delapan tabel studi lanjutan NB03; CSV eksplorasi awal tidak lagi ada di HEAD, tetapi tabel cache notebook 01 masih ada |
| `results/*.png` | Grafik EDA, preprocessing, training, kalibrasi, confusion matrix, bobot, dan transformasi NB03 |
| `docs/laporan_ieee/figures/` | Salinan grafik NB03 ditambah grafik ablasi lama |
| `solarflarenet_nb03_classweight_results.zip` | Arsip hasil NB03; default kode mengecualikan checkpoint .pt |
| `data/raw/Table2README.txt` | Metadata dataset upstream; CSV mentah tidak disimpan di Git |
| `docs/laporan_ieee/main.*` | Sumber laporan dan produk kompilasi; produk kompilasi bukan bukti training tambahan |

JSON pendamping memuat inventaris seluruh path dan daftar fungsi/kelas beserta posisi pada modul.

## Batas klaim

- Provenance notebook 01 terbatas karena error setup dan execution count kosong pada cache hasil. Tetap dokumentasikan hasil arsip, tetapi jangan menyebut satu eksekusi lengkap yang terverifikasi berhasil.
- Studi yang tersimpan mengatur satu seed; tidak ada confidence interval atau pengulangan seed.
- Ketiga tugas memakai observasi dari split yang sama. Total 155.739 observasi per tugas tidak boleh dikalikan tiga untuk menyatakan jumlah pengamatan unik.
- Tidak ada probabilitas per observasi atau checkpoint .pt dalam tree Git. Pemeriksaan tidak menggantikan validasi ulang training.
- Tahap 1 dan tahap 2 berbeda fitur, model, preprocessing, augmentasi, loss, anggaran training, dan threshold. Selisih skor tidak dapat diatribusikan ke satu faktor saja.
- Validation dipakai untuk pemilihan model, kalibrasi, dan threshold. Pernyataan independensi evaluasi harus spesifik pada test set.
- Magnitudo beberapa kolom SHARP tampak tidak lazim, tetapi label dan nilai yang sama ditemukan pada CSV resmi NJIT; belum ada bukti kesalahan pemetaan oleh proyek ini.
- Caption grafik harus sesuai: fig9 berisi TSS/BACC; fig10 berisi TSS/BACC/ACC.
- Penyebab gradien tidak stabil, reduksi overfitting, atau peningkatan signifikan tidak boleh dinyatakan pasti tanpa diagnostik dan pengulangan.

## Susunan yang disarankan untuk enam halaman IEEE

1. **Abstrak:** masalah ketimpangan, dua tahap penelitian, temuan per kelas, dan tradeoff probabilitas.
2. **Pendahuluan:** tujuan penelitian sendiri, dengan SolarFlareNet dan Liu sebagai landasan metodologis/data; hilangkan orientasi persentase capaian paper.
3. **Metode:** tabel split singkat, perbedaan setelan dua tahap, model dan modifikasi, metrik serta kalibrasi yang benar.
4. **Hasil eksplorasi awal:** tabel TSS/BSS untuk baseline/focal/all-40/Plus pada tiga kelas; tabel ablasi C. Beri catatan provenance arsip yang ringkas dan faktual.
5. **Hasil studi lanjutan:** tabel bobot, transformasi, dan kalibrasi; tampilkan precision/recall utama untuk konteks false alarm.
6. **Diskusi/kesimpulan:** metode terbaik bergantung kelas dan metrik; batas satu seed, protokol yang berbeda, dan provenance arsip; hindari klaim kausal yang tidak diuji.

Lampiran pendukung memuat seluruh tabel lengkap, statistik per fitur dan boxplot, kurva training, hyperparameter/scheduler rinci, pemetaan bukti file/sel, serta status kode notebook 02. Teks utama tetap perlu menyebut setiap tahap yang memiliki hasil, termasuk eksperimen yang menurunkan skor.
