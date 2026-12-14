# Laporan Teknis IEEE — Tugas Besar Deep Learning ITERA

Folder ini berisi naskah resmi format **IEEE Conference (`IEEEtran`)** untuk Tugas Besar Pembelajaran Mendalam (**IF25-40401**, Institut Teknologi Sumatera) yang sepenuhnya selaras dengan hasil eksperimen **Notebook 03 (`notebooks/03_SolarFlareNet_Imbalance_ClassWeight_and_Preprocessing.ipynb`)** serta arsip tahap pendahuluan (`notebooks/arsip/01_SolarFlareNet_Reimplementation_and_Experiments.ipynb`).

- **Video Presentasi YouTube:** https://youtu.be/D01gt9CfbRE
- **Peta Paper ke Kode:** [PAPER_TO_CODE.md](../../PAPER_TO_CODE.md)

## Isi Folder
- `main.tex` — Naskah utama laporan IEEE beserta hasil 18 eksperimen Notebook 03, evaluasi RQ1–RQ3, dan bagian *Video Link at YouTube*.
- `main.pdf` — Hasil kompilasi PDF terbaru dari `main.tex`.
- `identitas.tex` — Konfigurasi nama penulis, NIM, email, tautan video YouTube (`https://youtu.be/D01gt9CfbRE`), dan tanggal pernyataan.
- `paper_common.tex` — Konfigurasi paket LaTeX, tipografi IEEE, dan makro bersama.
- `references.bib` — Daftar pustaka format BibTeX (`IEEEtran`).
- `tables/` — Tabel LaTeX untuk naskah utama (`dataset_main.tex`, `training_main.tex`, `results_main.tex`, `calibration_main.tex`, `weights_main.tex`, `transforms_main.tex`, `exploratory_main.tex`, `ablation_main.tex`) serta tabel lampiran teknis (`lampiran_*.tex`).
- `figures/` — Grafik 300 DPI hasil eksperimen Notebook 03 (`nb03_fig*.png`, `rq1_class_weighting_metrics.png`, `rq2_preprocessing_metrics.png`, `rq3_isotonic_calibration.png`) dan grafik ablasi tahap pendahuluan (`fig4_ablation_C.png`).
- `evidence/` — Inventaris bukti keterlacakan (`research_inventory.md`, JSON inventaris, dan salinan CSV hasil eksperimen).

## Cara Membuka & Compile

### 1. Lewat VS Code / Antigravity IDE (Lokal)
1. Buka `docs/laporan_ieee/main.tex` di VS Code atau Antigravity IDE.
2. Pasang ekstensi **LaTeX Workshop** (`James-Yu.latex-workshop`) dan distribusi LaTeX lokal (**MiKTeX** atau **TeX Live**), lalu tekan `Ctrl + Alt + B` untuk build dan `Ctrl + Alt + V` untuk preview PDF, atau jalankan dari terminal:
   ```powershell
   cd docs/laporan_ieee
   latexmk -pdf main.tex
   ```

### 2. Lewat Overleaf (Tanpa Install LaTeX Lokal)
1. Kompres seluruh isi folder `docs/laporan_ieee/` (`main.tex`, `identitas.tex`, `paper_common.tex`, `references.bib`, `IEEEtran.cls`, `IEEEtran.bst`, folder `tables/`, dan folder `figures/`) menjadi file `.zip`.
2. Buka [Overleaf](https://www.overleaf.com/) → **New Project** → **Upload Project** → unggah file `.zip` tersebut.
3. Klik **Recompile** untuk menghasilkan PDF format IEEE 2 kolom.
