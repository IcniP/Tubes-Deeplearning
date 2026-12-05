"""Pipeline data NB03: Akuisisi NJIT, Audit EDA, Transformasi Non-Linear, Sekuens m=10, & GWN.

PIC Modul: Ali Akbar (123140162)
Mengimplementasikan seluruh alur data dari notebooks/03_SolarFlareNet_Imbalance_ClassWeight_and_Preprocessing.ipynb
beserta dukungan serialisasi preprocessor untuk ekspor .joblib dan kompatibilitas fungsi tahap pendahuluan.
"""

from pathlib import Path
import re
import shutil
import ssl
import tarfile
import tempfile
from typing import Dict, List, Optional, Tuple
from urllib.request import Request, urlopen
import zipfile

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from .config import (
    ALL_NJIT_CSVS,
    EXPECTED_RAW_CSVS,
    FLARE_CATEGORIES,
    ImbalanceModelConfig,
    META_COLUMNS,
    NJIT_ARCHIVE_URLS,
    NJIT_OPTIMAL_TOP_K,
    NJIT_PORTAL_URL,
    NJIT_README_URL,
    NON_FEATURE_COLUMNS,
    SHARP_9_FEATURES,
    SHARP_MAGNETIC_FEATURES,
)
from .metrics import compute_imbalance_class_weights


# =============================================================================
# 1. Akuisisi & Verifikasi Dataset Publik NJIT LSTMpredict (Sel 4 NB03)
# =============================================================================


def list_missing_njit_csvs(raw_root: Path) -> List[Path]:
    """Mengembalikan daftar berkas CSV utama (training/validation/testing) yang belum tersedia."""
    missing: List[Path] = []
    for cat in FLARE_CATEGORIES:
        for csv_name in EXPECTED_RAW_CSVS:
            fpath = raw_root / cat / csv_name
            if not fpath.exists() or fpath.stat().st_size == 0:
                missing.append(fpath)
    return missing


def detect_category_from_parts(parts) -> Optional[str]:
    """Mendeteksi kategori flare ('C', 'M', 'M5') dari nama berkas atau komponen path arsip."""
    for seg in reversed(parts):
        stem = Path(seg).stem.strip().upper()
        if stem in ("M5", "M5.0") or re.search(r"(^|[_\-\s])M5(\.0)?($|[_\-\s])", stem):
            return "M5"
        if stem == "M" or re.search(r"(^|[_\-\s])M($|[_\-\s])", stem):
            return "M"
        if stem == "C" or re.search(r"(^|[_\-\s])C($|[_\-\s])", stem):
            return "C"
    return None


def extract_njit_archive(
    archive_path: Path,
    raw_root: Path,
    hint_category: Optional[str] = None,
) -> int:
    """Mengekstrak berkas CSV NJIT (training/validation/testing & normalized_*) ke data/raw/{C,M,M5}/."""
    extracted = 0
    inferred_cat = hint_category or detect_category_from_parts([archive_path.name])

    if zipfile.is_zipfile(archive_path):
        with zipfile.ZipFile(archive_path, "r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                inner = Path(info.filename)
                if any(p.startswith("__MACOSX") or p.startswith(".") for p in inner.parts):
                    continue
                low_name = inner.name.lower()
                if low_name.endswith(".zip"):
                    nested_cat = detect_category_from_parts(inner.parts) or inferred_cat
                    with tempfile.TemporaryDirectory() as tmpdir:
                        nested_zip = Path(tmpdir) / inner.name
                        with zf.open(info) as s_in, open(nested_zip, "wb") as s_out:
                            shutil.copyfileobj(s_in, s_out)
                        extracted += extract_njit_archive(nested_zip, raw_root, hint_category=nested_cat)
                    continue
                if low_name in ALL_NJIT_CSVS:
                    cat_name = detect_category_from_parts(inner.parts[:-1]) or inferred_cat
                    if cat_name in FLARE_CATEGORIES:
                        dst_dir = raw_root / cat_name
                        dst_dir.mkdir(parents=True, exist_ok=True)
                        with zf.open(info) as s_in, open(dst_dir / low_name, "wb") as s_out:
                            shutil.copyfileobj(s_in, s_out)
                        extracted += 1
    elif tarfile.is_tarfile(archive_path):
        with tarfile.open(archive_path, "r:*") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                inner = Path(member.name)
                low_name = inner.name.lower()
                if low_name in ALL_NJIT_CSVS:
                    cat_name = detect_category_from_parts(inner.parts[:-1]) or inferred_cat
                    if cat_name in FLARE_CATEGORIES:
                        dst_dir = raw_root / cat_name
                        dst_dir.mkdir(parents=True, exist_ok=True)
                        stream = tf.extractfile(member)
                        if stream is not None:
                            with stream, open(dst_dir / low_name, "wb") as s_out:
                                shutil.copyfileobj(stream, s_out)
                            extracted += 1
    return extracted


def download_url_file(url: str, destination: Path, timeout_sec: int = 180) -> bool:
    """Mengunduh arsip dataset secara aman melalui file sementara `.part`."""
    req = Request(url, headers={"User-Agent": "Mozilla/5.0 (SolarFlareNet-SRC)"})
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix(destination.suffix + ".part")
    for ctx in (None, ssl._create_unverified_context()):
        try:
            with urlopen(req, timeout=timeout_sec, context=ctx) as resp:
                if getattr(resp, "status", 200) != 200:
                    return False
                with open(tmp, "wb") as fh:
                    shutil.copyfileobj(resp, fh, length=1024 * 512)
            if tmp.exists() and tmp.stat().st_size > 256:
                tmp.replace(destination)
                return True
            tmp.unlink(missing_ok=True)
        except Exception:
            tmp.unlink(missing_ok=True)
    return False


def prepare_njit_lstmpredict_dataset(
    raw_root: Path,
    scan_locations: Optional[List[Path]] = None,
) -> None:
    """Memastikan CSV C, M, M5 tersedia di raw_root dengan scan cache lokal lalu unduhan portal NJIT."""
    if not list_missing_njit_csvs(raw_root):
        return

    project_root = Path(__file__).resolve().parent.parent
    locations = list(scan_locations) if scan_locations is not None else [raw_root, project_root, project_root / "data"]

    for loc in locations:
        if not loc.exists():
            continue
        for cat in FLARE_CATEGORIES:
            for csv_name in ALL_NJIT_CSVS:
                src_csv = loc / cat / csv_name
                dst_csv = raw_root / cat / csv_name
                if src_csv.exists() and src_csv.resolve() != dst_csv.resolve() and not dst_csv.exists():
                    dst_csv.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src_csv, dst_csv)
            z_cand = loc / f"{cat}.zip"
            if z_cand.exists() and zipfile.is_zipfile(z_cand):
                extract_njit_archive(z_cand, raw_root, hint_category=cat)

    if not list_missing_njit_csvs(raw_root):
        return

    readme_path = raw_root / "Table2README.txt"
    if not readme_path.exists():
        download_url_file(NJIT_README_URL, readme_path, timeout_sec=30)

    for cat in FLARE_CATEGORIES:
        if all((raw_root / cat / f).exists() for f in EXPECTED_RAW_CSVS):
            continue
        url = NJIT_ARCHIVE_URLS[cat]
        zip_tmp = raw_root / f"{cat}.zip"
        if download_url_file(url, zip_tmp) and zipfile.is_zipfile(zip_tmp):
            extract_njit_archive(zip_tmp, raw_root, hint_category=cat)
        zip_tmp.unlink(missing_ok=True)

    still_missing = list_missing_njit_csvs(raw_root)
    if still_missing:
        msg = "\n  - ".join(str(p) for p in still_missing)
        raise FileNotFoundError(
            f"Dataset NJIT belum lengkap:\n  - {msg}\n"
            f"Unduh C.zip, M.zip, M5.zip dari {NJIT_PORTAL_URL}"
        )


# =============================================================================
# 2. Pembacaan CSV & Audit EDA Distribusi / Active Region Leakage (Sel 6 NB03)
# =============================================================================


def read_njit_splits(
    category: str,
    raw_root: Optional[Path] = None,
    use_prenormalized: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Memuat (training.csv, validation.csv, testing.csv) untuk kategori 'C', 'M', atau 'M5'."""
    root = raw_root if raw_root is not None else (Path(__file__).resolve().parent.parent / "data" / "raw")
    prefix = "normalized_" if use_prenormalized else ""
    cat_dir = root / category
    return (
        pd.read_csv(cat_dir / f"{prefix}training.csv"),
        pd.read_csv(cat_dir / f"{prefix}validation.csv"),
        pd.read_csv(cat_dir / f"{prefix}testing.csv"),
    )


def audit_njit_eda_distribution(
    raw_root: Optional[Path] = None,
) -> Tuple[pd.DataFrame, Dict[str, Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]]]:
    """Menghitung tabel audit distribusi kelas, imbalance, NaN/Inf, & zero overlap NOAA AR (Tabel 0 NB03)."""
    eda_rows = []
    splits_cache: Dict[str, Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]] = {}

    for cat in FLARE_CATEGORIES:
        tr_df, va_df, te_df = read_njit_splits(cat, raw_root=raw_root, use_prenormalized=False)
        splits_cache[cat] = (tr_df, va_df, te_df)
        ar_overlap = (
            len(set(tr_df["NOAA"]) & set(va_df["NOAA"]))
            + len(set(tr_df["NOAA"]) & set(te_df["NOAA"]))
            + len(set(va_df["NOAA"]) & set(te_df["NOAA"]))
        )
        feat_cols = [c for c in tr_df.columns if c not in NON_FEATURE_COLUMNS]

        for split_name, frame in [("Train", tr_df), ("Validation", va_df), ("Test", te_df)]:
            lbl_clean = frame["label"].astype(str).str.strip().str.lower()
            n_pos = int((lbl_clean == "positive").sum())
            n_neg = int((lbl_clean == "negative").sum())
            nan_count = int(frame[feat_cols].isna().sum().sum())
            inf_count = int(np.isinf(frame[feat_cols].to_numpy(dtype=np.float64)).sum())
            eda_rows.append({
                "Kelas": f">={cat}",
                "Split": split_name,
                "Total Baris": len(frame),
                "Positif (Flare)": n_pos,
                "Negatif (Non-Flare)": n_neg,
                "Proporsi Positif (%)": round(100.0 * n_pos / max(len(frame), 1), 2),
                "Rasio Imbalance (Neg:Pos)": round(n_neg / max(n_pos, 1), 2),
                "NOAA AR Unik": int(frame["NOAA"].nunique()),
                "NaN / Inf": f"{nan_count} / {inf_count}",
                "Overlap NOAA AR": ar_overlap,
            })

    return pd.DataFrame(eda_rows), splits_cache


# =============================================================================
# 3. Seleksi Fitur & Prapemrosesan Non-Linear Serializable (Sel 9 & 13 NB03)
# =============================================================================


def select_njit_features(
    dataframe: pd.DataFrame,
    feature_mode: str = "njit_top_k",
    flare_category: str = "C",
) -> List[str]:
    """Memilih kolom fitur: 'sharp9' (Table 4), 'njit_top_k' (14/22/20 fitur terbaik NJIT), atau 'all40'."""
    all_cols = [c for c in dataframe.columns if c not in NON_FEATURE_COLUMNS]
    if feature_mode == "sharp9":
        missing = [c for c in SHARP_MAGNETIC_FEATURES if c not in dataframe.columns]
        if missing:
            raise ValueError(f"Kolom SHARP-9 tidak ditemukan di CSV: {missing}")
        return list(SHARP_MAGNETIC_FEATURES)
    if feature_mode == "njit_top_k":
        return all_cols[: NJIT_OPTIMAL_TOP_K.get(flare_category, 20)]
    if feature_mode == "all40":
        return all_cols
    raise ValueError(f"feature_mode tidak dikenali: {feature_mode}. Gunakan 'sharp9', 'njit_top_k', atau 'all40'.")


def get_feature_columns(
    df: pd.DataFrame,
    feature_mode: str = "sharp9",
    flare_category: str = "C",
) -> List[str]:
    """Alias kompatibilitas tahap pendahuluan untuk seleksi daftar kolom fitur."""
    return select_njit_features(df, feature_mode=feature_mode, flare_category=flare_category)


def _extract_numeric_matrix(
    df: pd.DataFrame,
    feature_columns: List[str],
    medians: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Mengonversi kolom fitur menjadi matriks float64 bersih dengan imputasi median."""
    num_df = (
        df[feature_columns]
        .apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
    )
    if medians is None:
        med_series = num_df.median(axis=0).fillna(0.0)
        med_arr = med_series.to_numpy(dtype=np.float64)
        filled = num_df.fillna(med_series).to_numpy(dtype=np.float64)
    else:
        med_arr = np.asarray(medians, dtype=np.float64)
        med_map = {col: float(val) for col, val in zip(feature_columns, med_arr)}
        filled = num_df.fillna(value=med_map).to_numpy(dtype=np.float64)
    return filled, med_arr


def _apply_preprocessor_array(arr: np.ndarray, preprocessor: Dict[str, object]) -> np.ndarray:
    """Menerapkan parameter transformasi yang tersimpan tanpa closure agar 100% aman joblib."""
    method = preprocessor["transform_method"]

    if method == "minmax":
        low_bounds = preprocessor["low_bounds"]
        high_bounds = preprocessor["high_bounds"]
        f_min = preprocessor["f_min"]
        denom = preprocessor["denom"]
        arr_c = np.clip(arr, low_bounds, high_bounds)
        return np.clip((arr_c - f_min) / denom, 0.0, 1.0).astype(np.float32)

    if method == "signed_log_minmax":
        ref_scale = preprocessor["ref_scale"]
        log_lo = preprocessor["log_lo"]
        log_hi = preprocessor["log_hi"]
        l_min = preprocessor["l_min"]
        l_denom = preprocessor["l_denom"]
        arr_l = np.sign(arr) * np.log1p(np.abs(arr) / ref_scale)
        arr_l = np.clip(arr_l, log_lo, log_hi)
        return np.clip((arr_l - l_min) / l_denom, 0.0, 1.0).astype(np.float32)

    if method == "yeo_johnson_minmax":
        active_cols = preprocessor["active_cols"]
        pre_lo = preprocessor["pre_lo"]
        pre_hi = preprocessor["pre_hi"]
        pt = preprocessor["power_transformer"]
        pt_min = preprocessor["pt_min"]
        pt_denom = preprocessor["pt_denom"]

        out_pt = np.zeros_like(arr, dtype=np.float64)
        if np.any(active_cols) and pt is not None:
            arr_c = np.clip(arr[:, active_cols], pre_lo, pre_hi)
            out_pt[:, active_cols] = pt.transform(arr_c)
        out_pt = np.clip(out_pt, -4.0, 4.0)
        return np.clip((out_pt - pt_min) / pt_denom, 0.0, 1.0).astype(np.float32)

    raise ValueError(f"transform_method tidak dikenali: {method}")


def fit_feature_preprocessor(
    train_df: pd.DataFrame,
    feature_columns: List[str],
    transform_method: str = "minmax",
    lower_q: float = 0.005,
    upper_q: float = 0.995,
    eps: float = 1e-8,
) -> Dict[str, object]:
    """Menghitung seluruh statistik preprocessing HANYA pada train_df untuk mencegah data leakage."""
    train_filled, medians = _extract_numeric_matrix(train_df, feature_columns)

    raw_min = np.min(train_filled, axis=0)
    raw_max = np.max(train_filled, axis=0)
    raw_mean = np.mean(train_filled, axis=0)
    raw_std = np.std(train_filled, axis=0)

    low_bounds = np.quantile(train_filled, lower_q, axis=0)
    high_bounds = np.quantile(train_filled, upper_q, axis=0)
    degenerate = (high_bounds - low_bounds) < eps
    if np.any(degenerate):
        low_bounds[degenerate] = raw_min[degenerate]
        high_bounds[degenerate] = raw_max[degenerate]

    preprocessor: Dict[str, object] = {
        "transform_method": transform_method,
        "feature_columns": list(feature_columns),
        "medians": medians,
        "raw_min": raw_min,
        "raw_mean": raw_mean,
        "raw_std": raw_std,
        "raw_max": raw_max,
        "low_bounds": low_bounds,
        "high_bounds": high_bounds,
        "eps": float(eps),
    }

    if transform_method == "minmax":
        train_clipped = np.clip(train_filled, low_bounds, high_bounds)
        f_min = np.min(train_clipped, axis=0)
        f_max = np.max(train_clipped, axis=0)
        denom = np.where((f_max - f_min) < eps, 1.0, f_max - f_min)
        preprocessor.update({"f_min": f_min, "f_max": f_max, "denom": denom})

    elif transform_method == "signed_log_minmax":
        abs_tr = np.abs(train_filled)
        ref_scale = np.zeros(train_filled.shape[1], dtype=np.float64)
        for j in range(train_filled.shape[1]):
            nz = abs_tr[:, j][abs_tr[:, j] > eps]
            ref_scale[j] = float(np.median(nz)) if len(nz) > 0 else 1.0
        ref_scale = np.where(ref_scale < eps, 1.0, ref_scale)

        tr_log = np.sign(train_filled) * np.log1p(np.abs(train_filled) / ref_scale)
        log_lo = np.quantile(tr_log, 0.001, axis=0)
        log_hi = np.quantile(tr_log, 0.999, axis=0)
        deg_l = (log_hi - log_lo) < eps
        if np.any(deg_l):
            log_lo[deg_l] = np.min(tr_log[:, deg_l], axis=0)
            log_hi[deg_l] = np.max(tr_log[:, deg_l], axis=0)
        tr_log_c = np.clip(tr_log, log_lo, log_hi)
        l_min = np.min(tr_log_c, axis=0)
        l_max = np.max(tr_log_c, axis=0)
        l_denom = np.where((l_max - l_min) < eps, 1.0, l_max - l_min)
        preprocessor.update({
            "ref_scale": ref_scale,
            "log_lo": log_lo,
            "log_hi": log_hi,
            "l_min": l_min,
            "l_max": l_max,
            "l_denom": l_denom,
        })

    elif transform_method == "yeo_johnson_minmax":
        from sklearn.preprocessing import PowerTransformer

        col_std = np.std(train_filled, axis=0)
        active_cols = col_std > eps
        pt = PowerTransformer(method="yeo-johnson", standardize=True)
        tr_pt = np.zeros_like(train_filled, dtype=np.float64)
        if np.any(active_cols):
            pre_lo = np.quantile(train_filled[:, active_cols], 0.0005, axis=0)
            pre_hi = np.quantile(train_filled[:, active_cols], 0.9995, axis=0)
            tr_pt[:, active_cols] = pt.fit_transform(np.clip(train_filled[:, active_cols], pre_lo, pre_hi))
        else:
            pre_lo = np.array([], dtype=np.float64)
            pre_hi = np.array([], dtype=np.float64)
            pt = None

        tr_pt_c = np.clip(tr_pt, -4.0, 4.0)
        pt_min = np.min(tr_pt_c, axis=0)
        pt_max = np.max(tr_pt_c, axis=0)
        pt_denom = np.where((pt_max - pt_min) < eps, 1.0, pt_max - pt_min)
        preprocessor.update({
            "active_cols": active_cols,
            "pre_lo": pre_lo,
            "pre_hi": pre_hi,
            "power_transformer": pt,
            "pt_min": pt_min,
            "pt_max": pt_max,
            "pt_denom": pt_denom,
        })
    else:
        raise ValueError(f"transform_method tidak dikenali: {transform_method}")

    return preprocessor


def transform_dataframe_with_preprocessor(
    df: pd.DataFrame,
    preprocessor: Dict[str, object],
) -> pd.DataFrame:
    """Menerapkan objek preprocessor tersimpan pada DataFrame train, validation, test, atau data uji baru."""
    feature_columns: List[str] = list(preprocessor["feature_columns"])
    meta_cols = [c for c in NON_FEATURE_COLUMNS if c in df.columns]
    out = df[meta_cols].copy() if meta_cols else pd.DataFrame(index=df.index)
    vals, _ = _extract_numeric_matrix(df, feature_columns, medians=preprocessor["medians"])
    scaled = _apply_preprocessor_array(vals, preprocessor)
    scaled_block = pd.DataFrame(scaled, columns=feature_columns, index=out.index)
    return pd.concat([out, scaled_block], axis=1)


def clean_and_minmax_scale_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_columns: List[str],
    transform_method: str = "minmax",
    lower_q: float = 0.005,
    upper_q: float = 0.995,
    eps: float = 1e-8,
    return_preprocessor: bool = False,
):
    """
    Membersihkan NaN/Inf lalu menerapkan penskalaan [0, 1] (fit HANYA pada train_df, nol data leakage):
    - 'minmax'             : Winsorization (0.5%-99.5%) + Min-Max linear Eq. (8).
    - 'signed_log_minmax'  : Transformasi non-linear sign(x)*log1p(|x|/scale_med) + Min-Max [0, 1].
    - 'yeo_johnson_minmax' : PowerTransformer(yeo-johnson) + clip [-4, 4] sigma + Min-Max [0, 1].
    """
    preprocessor = fit_feature_preprocessor(
        train_df,
        feature_columns=feature_columns,
        transform_method=transform_method,
        lower_q=lower_q,
        upper_q=upper_q,
        eps=eps,
    )

    tr_scaled = transform_dataframe_with_preprocessor(train_df, preprocessor)
    va_scaled = transform_dataframe_with_preprocessor(val_df, preprocessor)
    te_scaled = transform_dataframe_with_preprocessor(test_df, preprocessor)

    scaled_vals = tr_scaled[feature_columns].to_numpy(dtype=np.float32)
    stats_df = pd.DataFrame({
        "Fitur": feature_columns,
        "Metode": transform_method,
        "Raw Min": preprocessor["raw_min"],
        "Raw Mean": preprocessor["raw_mean"],
        "Raw Std": preprocessor["raw_std"],
        "Raw Max": preprocessor["raw_max"],
        "Scaled Min": np.min(scaled_vals, axis=0),
        "Scaled Mean": np.mean(scaled_vals, axis=0),
        "Scaled Std": np.std(scaled_vals, axis=0),
        "Scaled Max": np.max(scaled_vals, axis=0),
        "Skew Sesudah": [float(pd.Series(scaled_vals[:, j]).skew()) for j in range(len(feature_columns))],
    })
    if return_preprocessor:
        return tr_scaled, va_scaled, te_scaled, stats_df, preprocessor
    return tr_scaled, va_scaled, te_scaled, stats_df


def compute_iqr_outlier_pct(values: pd.Series) -> float:
    """Menghitung persentase titik di luar batas whisker boxplot 1,5 x IQR."""
    series = pd.Series(values, dtype=np.float64)
    q1, q3 = float(series.quantile(0.25)), float(series.quantile(0.75))
    iqr = q3 - q1
    return float(((series < q1 - 1.5 * iqr) | (series > q3 + 1.5 * iqr)).mean() * 100.0)


def compare_nonlinear_transforms_table(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    features: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Membuat tabel perbandingan skewness & % outlier boxplot ketiga metode penskalaan (Tabel 1b NB03)."""
    feat_list = list(features) if features is not None else list(SHARP_MAGNETIC_FEATURES)
    tr_mm, _, _, _ = clean_and_minmax_scale_splits(train_df, val_df, test_df, feat_list, "minmax")
    tr_lg, _, _, _ = clean_and_minmax_scale_splits(train_df, val_df, test_df, feat_list, "signed_log_minmax")
    tr_yj, _, _, _ = clean_and_minmax_scale_splits(train_df, val_df, test_df, feat_list, "yeo_johnson_minmax")

    rows = []
    for feat in feat_list:
        rows.append({
            "Parameter SHARP": feat,
            "Skew (Min-Max)": round(float(tr_mm[feat].skew()), 3),
            "Skew (Signed Log1p)": round(float(tr_lg[feat].skew()), 3),
            "Skew (Yeo-Johnson)": round(float(tr_yj[feat].skew()), 3),
            "Outlier Boxplot Min-Max (%)": round(compute_iqr_outlier_pct(tr_mm[feat]), 2),
            "Outlier Boxplot Log1p (%)": round(compute_iqr_outlier_pct(tr_lg[feat]), 2),
            "Outlier Boxplot Yeo-Johnson (%)": round(compute_iqr_outlier_pct(tr_yj[feat]), 2),
        })
    return pd.DataFrame(rows)


# =============================================================================
# 4. Pembentukan Sekuens m=10 (Left Zero-Padding + Delta Temporal) & GWN
# =============================================================================


def parse_timestamps_to_hours(ts_series: pd.Series) -> Tuple[Optional[np.ndarray], bool]:
    """Mengurai kolom timestamp ke satuan jam relatif epoch secara aman lintas versi Pandas."""
    cleaned = ts_series.astype(str).str.strip().str.replace("T", " ", regex=False).str.replace("Z", "", regex=False)
    parsed = pd.to_datetime(cleaned, errors="coerce")
    if parsed.notna().mean() < 0.99:
        return None, False
    if parsed.isna().any():
        parsed = parsed.ffill().bfill()
    if getattr(parsed.dt, "tz", None) is not None:
        parsed = parsed.dt.tz_convert("UTC").dt.tz_localize(None)
    hours = (parsed - pd.Timestamp("1970-01-01")).dt.total_seconds().to_numpy(dtype=np.float64) / 3600.0
    return hours, True


def build_temporal_sequences(
    scaled_df: pd.DataFrame,
    feature_columns: List[str],
    window_length: int = 10,
    append_temporal_deltas: bool = True,
    max_gap_hours: float = 1.5,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Membentuk tensor sekuens 3D (N, m=10, F) per pasangan (NOAA, HARP) secara kronologis:
    - Left zero-padding sepanjang m-1 di awal tiap Active Region (setelah normalisasi).
    - Delta temporal antarjam dx_t = x_t - x_{t-1} yang gap-aware (0 bila jeda > 1.5 jam).
    """
    work_df = scaled_df.copy()
    has_ts_col = "timestamp" in work_df.columns
    if has_ts_col:
        ts_hours, has_ts = parse_timestamps_to_hours(work_df["timestamp"])
    else:
        ts_hours, has_ts = None, False

    if has_ts:
        work_df["_ts_hr"] = ts_hours
        sort_cols = ["NOAA", "HARP", "_ts_hr"] if "HARP" in work_df.columns else ["NOAA", "_ts_hr"]
    elif "NOAA" in work_df.columns and has_ts_col:
        sort_cols = ["NOAA", "HARP", "timestamp"] if "HARP" in work_df.columns else ["NOAA", "timestamp"]
    else:
        sort_cols = [c for c in ["NOAA", "HARP"] if c in work_df.columns]

    sorted_df = work_df.sort_values(sort_cols, kind="mergesort").reset_index(drop=True) if sort_cols else work_df.reset_index(drop=True)
    n_samples = len(sorted_df)
    base_dim = len(feature_columns)
    out_dim = base_dim * 2 if append_temporal_deltas else base_dim

    sequences = np.zeros((n_samples, window_length, out_dim), dtype=np.float32)
    if "label" in sorted_df.columns:
        labels = (sorted_df["label"].astype(str).str.strip().str.lower() == "positive").to_numpy(dtype=np.int64)
    else:
        labels = np.zeros(n_samples, dtype=np.int64)

    feat_arr = sorted_df[feature_columns].to_numpy(dtype=np.float32)

    if "NOAA" in sorted_df.columns:
        noaa_arr = sorted_df["NOAA"].to_numpy()
        if "HARP" in sorted_df.columns:
            harp_arr = sorted_df["HARP"].to_numpy()
            cuts = np.flatnonzero((noaa_arr[1:] != noaa_arr[:-1]) | (harp_arr[1:] != harp_arr[:-1])) + 1
        else:
            cuts = np.flatnonzero(noaa_arr[1:] != noaa_arr[:-1]) + 1
        starts = np.concatenate(([0], cuts))
        ends = np.concatenate((cuts, [n_samples]))
    else:
        starts = np.array([0], dtype=np.int64)
        ends = np.array([n_samples], dtype=np.int64)

    hr_arr = sorted_df["_ts_hr"].to_numpy(dtype=np.float64) if has_ts else None

    for s_idx, e_idx in zip(starts, ends):
        reg = feat_arr[s_idx:e_idx]
        reg_len = e_idx - s_idx

        if append_temporal_deltas:
            deltas = np.zeros_like(reg)
            if reg_len > 1:
                diff = reg[1:] - reg[:-1]
                if hr_arr is not None:
                    dt = hr_arr[s_idx + 1 : e_idx] - hr_arr[s_idx : e_idx - 1]
                    valid_step = (dt > 0.0) & (dt <= max_gap_hours)
                    diff = diff * valid_step[:, None].astype(np.float32)
                deltas[1:] = diff
            reg_full = np.concatenate([reg, deltas], axis=1)
        else:
            reg_full = reg

        padded = np.zeros((window_length - 1 + reg_len, out_dim), dtype=np.float32)
        padded[window_length - 1 :] = reg_full
        win_view = sliding_window_view(padded, window_shape=window_length, axis=0)
        sequences[s_idx:e_idx] = np.swapaxes(win_view, 1, 2)

    return sequences, labels, sorted_df


def apply_controlled_gwn(
    train_sequences: np.ndarray,
    train_labels: np.ndarray,
    noise_std_ratio: float = 0.05,
    target_pos_neg_ratio: float = 0.20,
    max_pos_multiplier: float = 3.5,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Augmentasi Gaussian White Noise (5% std) terkendali pada sampel Positive saja,
    sehingga masih menyisakan ketidakseimbangan alami yang ditangani oleh Class Weights.
    """
    pos_idx = np.flatnonzero(train_labels == 1)
    neg_idx = np.flatnonzero(train_labels == 0)
    n_pos, n_neg = len(pos_idx), len(neg_idx)
    if n_pos == 0:
        return train_sequences, train_labels

    desired_pos = min(int(n_neg * target_pos_neg_ratio), int(n_pos * max_pos_multiplier))
    n_add = desired_pos - n_pos
    if n_add <= 0:
        return train_sequences, train_labels

    rng = np.random.default_rng(seed)
    feat_std = np.std(train_sequences, axis=(0, 1), keepdims=True).astype(np.float32)
    chosen = rng.choice(pos_idx, size=n_add, replace=True)
    base_pos = train_sequences[chosen]
    noise = rng.normal(0.0, 1.0, size=base_pos.shape).astype(np.float32) * (feat_std * noise_std_ratio)
    non_pad_mask = (np.abs(base_pos).sum(axis=-1, keepdims=True) > 0).astype(np.float32)

    X_aug = base_pos + noise * non_pad_mask
    y_aug = np.ones(n_add, dtype=np.int64)
    X_out = np.concatenate([train_sequences, X_aug], axis=0)
    y_out = np.concatenate([train_labels, y_aug], axis=0)
    perm = rng.permutation(len(y_out))
    return X_out[perm], y_out[perm]


class FlareTensorDataset(Dataset):
    """PyTorch Dataset untuk sekuens deret waktu flare berdimensi (m, F)."""

    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.from_numpy(X).float()
        self.y = torch.from_numpy(y).long()

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx]


# Alias kompatibilitas tahap pendahuluan
SolarFlareSequenceDataset = FlareTensorDataset


def prepare_imbalance_dataloaders(
    cfg: ImbalanceModelConfig,
    raw_splits: Optional[Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]] = None,
    num_workers: int = 0,
) -> Dict[str, object]:
    """Pipeline lengkap NB03: load -> seleksi NJIT Top-K -> scaling non-linear -> sequence m=10 -> GWN -> class weight."""
    if raw_splits is None:
        prepare_njit_lstmpredict_dataset(cfg.raw_data_root)
        tr_raw, va_raw, te_raw = read_njit_splits(cfg.flare_category, raw_root=cfg.raw_data_root)
    else:
        tr_raw, va_raw, te_raw = raw_splits

    feat_cols = select_njit_features(tr_raw, cfg.feature_mode, cfg.flare_category)
    tr_sc, va_sc, te_sc, stats_df, preprocessor = clean_and_minmax_scale_splits(
        tr_raw,
        va_raw,
        te_raw,
        feat_cols,
        transform_method=cfg.scaling_method,
        return_preprocessor=True,
    )

    X_tr, y_tr, _ = build_temporal_sequences(
        tr_sc, feat_cols, window_length=cfg.window_length,
        append_temporal_deltas=cfg.append_temporal_deltas, max_gap_hours=cfg.max_gap_hours,
    )
    X_va, y_va, _ = build_temporal_sequences(
        va_sc, feat_cols, window_length=cfg.window_length,
        append_temporal_deltas=cfg.append_temporal_deltas, max_gap_hours=cfg.max_gap_hours,
    )
    X_te, y_te, _ = build_temporal_sequences(
        te_sc, feat_cols, window_length=cfg.window_length,
        append_temporal_deltas=cfg.append_temporal_deltas, max_gap_hours=cfg.max_gap_hours,
    )

    raw_counts = {"neg": int((y_tr == 0).sum()), "pos": int((y_tr == 1).sum())}
    if cfg.use_gwn_augmentation:
        X_tr, y_tr = apply_controlled_gwn(
            X_tr,
            y_tr,
            noise_std_ratio=cfg.gwn_noise_std_ratio,
            target_pos_neg_ratio=cfg.gwn_target_pos_neg_ratio,
            max_pos_multiplier=cfg.gwn_max_pos_multiplier,
            seed=cfg.seed,
        )
    train_counts = {"neg": int((y_tr == 0).sum()), "pos": int((y_tr == 1).sum())}

    class_weights_np, weight_meta = compute_imbalance_class_weights(
        y_tr,
        scheme=cfg.class_weight_scheme,
        power_alpha=cfg.power_weight_alpha,
        effective_beta=cfg.effective_beta,
        max_weight_cap=cfg.max_class_weight_cap,
    )

    pin = torch.cuda.is_available()
    persist = num_workers > 0
    return {
        "train_loader": DataLoader(
            FlareTensorDataset(X_tr, y_tr),
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin,
            persistent_workers=persist,
        ),
        "val_loader": DataLoader(
            FlareTensorDataset(X_va, y_va),
            batch_size=cfg.batch_size * 2,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin,
            persistent_workers=persist,
        ),
        "test_loader": DataLoader(
            FlareTensorDataset(X_te, y_te),
            batch_size=cfg.batch_size * 2,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin,
            persistent_workers=persist,
        ),
        "input_dim": int(X_tr.shape[-1]),
        "base_features": feat_cols,
        "raw_counts": raw_counts,
        "train_counts": train_counts,
        "val_counts": {"neg": int((y_va == 0).sum()), "pos": int((y_va == 1).sum())},
        "test_counts": {"neg": int((y_te == 0).sum()), "pos": int((y_te == 1).sum())},
        "class_weights": class_weights_np,
        "weight_meta": weight_meta,
        "preprocessor": preprocessor,
        "scaling_stats_df": stats_df,
        "y_train": y_tr,
        "y_val": y_va,
        "y_test": y_te,
    }


# =============================================================================
# 5. Fungsi Legacy Tahap Pendahuluan (Kompatibilitas Arsip Notebook 01)
# =============================================================================


def minmax_normalize_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: List[str],
    eps: float = 1e-8,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    """Min-Max Normalization Persamaan (8) tahap pendahuluan (kompatibilitas arsip Notebook 01)."""
    train_vals = train_df[feature_cols].to_numpy(dtype=np.float32)
    f_min = np.min(train_vals, axis=0)
    f_max = np.max(train_vals, axis=0)
    denom = np.where((f_max - f_min) < eps, 1.0, f_max - f_min)

    def _transform(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        vals = out[feature_cols].to_numpy(dtype=np.float32)
        normed = (vals - f_min) / denom
        out[feature_cols] = np.clip(normed, -0.5, 1.5)
        return out

    return _transform(train_df), _transform(val_df), _transform(test_df), f_min, f_max


def build_ar_sequences(
    df: pd.DataFrame,
    feature_cols: List[str],
    seq_len: int = 10,
) -> Tuple[np.ndarray, np.ndarray]:
    """Membentuk window time-series [x_{t-m+1}, ..., x_t] per NOAA AR (kompatibilitas tahap pendahuluan)."""
    df_sorted = df.sort_values(["NOAA", "timestamp"]).reset_index(drop=True)
    num_samples = len(df_sorted)
    num_features = len(feature_cols)

    X = np.zeros((num_samples, seq_len, num_features), dtype=np.float32)
    y = (df_sorted["label"].astype(str).str.strip().str.lower() == "positive").to_numpy(dtype=np.int64)

    feats = df_sorted[feature_cols].to_numpy(dtype=np.float32)
    noaa_ids = df_sorted["NOAA"].to_numpy()
    change_idx = np.flatnonzero(noaa_ids[1:] != noaa_ids[:-1]) + 1
    starts = np.concatenate(([0], change_idx))
    ends = np.concatenate((change_idx, [num_samples]))

    for s, e in zip(starts, ends):
        ar_feats = feats[s:e]
        ar_len = e - s
        padded = np.vstack([np.zeros((seq_len - 1, num_features), dtype=np.float32), ar_feats])
        for i in range(ar_len):
            X[s + i] = padded[i : i + seq_len]

    return X, y


def apply_gwn_augmentation(
    X_train: np.ndarray,
    y_train: np.ndarray,
    std_ratio: float = 0.05,
    max_augment_ratio: float = 1.0,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Gaussian White Noise (GWN) tahap pendahuluan (oversampling hingga rasio target)."""
    pos_idx = np.flatnonzero(y_train == 1)
    neg_idx = np.flatnonzero(y_train == 0)
    n_pos, n_neg = len(pos_idx), len(neg_idx)

    if n_pos == 0 or n_pos >= int(n_neg * max_augment_ratio):
        return X_train, y_train

    target_pos = int(n_neg * max_augment_ratio)
    n_to_generate = target_pos - n_pos

    rng = np.random.default_rng(seed)
    feat_std = np.std(X_train, axis=(0, 1), keepdims=True).astype(np.float32)
    noise_std = feat_std * std_ratio

    sampled_idx = rng.choice(pos_idx, size=n_to_generate, replace=True)
    X_pos_sampled = X_train[sampled_idx]
    noise = rng.normal(loc=0.0, scale=1.0, size=X_pos_sampled.shape).astype(np.float32) * noise_std

    non_pad_mask = (np.abs(X_pos_sampled).sum(axis=-1, keepdims=True) > 0).astype(np.float32)
    X_aug = X_pos_sampled + noise * non_pad_mask
    y_aug = np.ones(n_to_generate, dtype=np.int64)

    X_out = np.concatenate([X_train, X_aug], axis=0)
    y_out = np.concatenate([y_train, y_aug], axis=0)
    perm = rng.permutation(len(y_out))
    return X_out[perm], y_out[perm]


def load_flare_splits(data_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Memuat training.csv, validation.csv, dan testing.csv dari direktori kategori."""
    return (
        pd.read_csv(data_dir / "training.csv"),
        pd.read_csv(data_dir / "validation.csv"),
        pd.read_csv(data_dir / "testing.csv"),
    )


def prepare_dataloaders(
    data_dir: Path,
    feature_mode: str = "sharp9",
    seq_len: int = 10,
    batch_size: int = 256,
    use_gwn_augmentation: bool = True,
    gwn_std_ratio: float = 0.05,
    max_augment_ratio: float = 1.0,
    seed: int = 42,
    num_workers: int = 0,
) -> Dict[str, object]:
    """Pipeline lengkap tahap pendahuluan (kompatibilitas arsip Notebook 01)."""
    train_df, val_df, test_df = load_flare_splits(data_dir)
    feature_cols = get_feature_columns(train_df, feature_mode)

    train_norm, val_norm, test_norm, _, _ = minmax_normalize_splits(
        train_df, val_df, test_df, feature_cols
    )

    X_train, y_train = build_ar_sequences(train_norm, feature_cols, seq_len=seq_len)
    X_val, y_val = build_ar_sequences(val_norm, feature_cols, seq_len=seq_len)
    X_test, y_test = build_ar_sequences(test_norm, feature_cols, seq_len=seq_len)

    raw_train_counts = {"neg": int((y_train == 0).sum()), "pos": int((y_train == 1).sum())}

    if use_gwn_augmentation:
        X_train, y_train = apply_gwn_augmentation(
            X_train,
            y_train,
            std_ratio=gwn_std_ratio,
            max_augment_ratio=max_augment_ratio,
            seed=seed,
        )

    aug_train_counts = {"neg": int((y_train == 0).sum()), "pos": int((y_train == 1).sum())}
    use_pin = torch.cuda.is_available()
    use_persistent = num_workers > 0

    return {
        "train_loader": DataLoader(
            SolarFlareSequenceDataset(X_train, y_train),
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=use_pin,
            persistent_workers=use_persistent,
        ),
        "val_loader": DataLoader(
            SolarFlareSequenceDataset(X_val, y_val),
            batch_size=batch_size * 2,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=use_pin,
            persistent_workers=use_persistent,
        ),
        "test_loader": DataLoader(
            SolarFlareSequenceDataset(X_test, y_test),
            batch_size=batch_size * 2,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=use_pin,
            persistent_workers=use_persistent,
        ),
        "feature_cols": feature_cols,
        "num_features": len(feature_cols),
        "raw_train_counts": raw_train_counts,
        "aug_train_counts": aug_train_counts,
        "val_counts": {"neg": int((y_val == 0).sum()), "pos": int((y_val == 1).sum())},
        "test_counts": {"neg": int((y_test == 0).sum()), "pos": int((y_test == 1).sum())},
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
    }
