# Laporan Teknis IEEE (4–6 Halaman) — Tugas Besar Deep Learning ITERA

Folder ini berisi template resmi **IEEE Conference (`IEEEtran`)** yang kompatibel dengan template Overleaf (`grfzhhncsfqne`) dan sudah diisi dengan draf lengkap hasil eksperimen terbaru dari `notebooks/03_SolarFlareNet_Imbalance_ClassWeight_and_Preprocessing.ipynb` serta `results/`.

## Isi Folder
- `main.tex` — Naskah utama laporan IEEE (ubah nama, NIM, dan email anggota kelompok pada blok `\author{...}`).
- `references.bib` — Daftar pustaka format BibTeX (`IEEEtran`).
- `figures/` — Seluruh grafik 300 DPI hasil eksperimen terbaru (`nb03_fig*.png` & `fig4_ablation_C.png`).

## Cara Membuka & Compile

### 1. Lewat VS Code / Antigravity IDE
1. Buka file `docs/laporan_ieee/main.tex` di VS Code atau Antigravity IDE.
2. Untuk preview PDF langsung di VS Code/Antigravity, pasang ekstensi **LaTeX Workshop** (`James-Yu.latex-workshop`) dan distribusi LaTeX lokal (mis. **MiKTeX** atau **TeX Live**), lalu tekan `Ctrl + Alt + B` untuk build dan `Ctrl + Alt + V` untuk preview PDF.

### 2. Lewat Overleaf (Tanpa Install LaTeX Lokal — Paling Praktis)
1. Kompres seluruh isi folder `docs/laporan_ieee/` (`main.tex`, `references.bib`, dan folder `figures/`) menjadi file `.zip`.
2. Buka [Overleaf](https://www.overleaf.com/) → **New Project** → **Upload Project** → unggah file `.zip` tersebut.
3. Klik **Recompile** untuk menghasilkan PDF format IEEE 2 kolom (4–6 halaman).
