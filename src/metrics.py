"""Perhitungan skema bobot ketimpangan kelas, metrik deterministik (Eq. 1-5), metrik probabilistik
(Eq. 6-7), kalibrasi Isotonic Regression, dan penalaan ambang validasi sesuai Notebook 03.

Penanggung Jawab Modul (Commit PIC): Awi Septian Prasetyo (123140201)
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .config import FLARE_CATEGORIES, SCHEMES_TO_INSPECT


def compute_imbalance_class_weights(
    labels: np.ndarray,
    scheme: str = "power_balanced",
    power_alpha: float = 0.65,
    effective_beta: float = 0.9995,
    max_weight_cap: float = 15.0,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Menghitung bobot kelas `[w_neg, w_pos]` untuk menangani data imbalance pada fungsi loss PyTorch (NB03 Sel 15):
    - `unweighted`       : `[1.0, 1.0]`
    - `inverse_balanced` : `w_pos = clip(N_neg / N_pos, 1.0, max_weight_cap)`
    - `effective_number` : Cui et al. (CVPR 2019) dengan `E_n = (1 - beta^n) / (1 - beta)`
    - `power_balanced`   : `w_pos = clip((N_neg / N_pos)^power_alpha, 1.0, max_weight_cap)`
    """
    y = np.asarray(labels, dtype=np.int64)
    n_neg = max(int((y == 0).sum()), 1)
    n_pos = max(int((y == 1).sum()), 1)
    imbalance_ratio = float(n_neg / n_pos)

    if scheme == "unweighted":
        w_neg, w_pos = 1.0, 1.0
    elif scheme == "inverse_balanced":
        w_neg = 1.0
        w_pos = float(np.clip(imbalance_ratio, 1.0, max_weight_cap))
    elif scheme == "effective_number":
        eff_neg = (1.0 - (effective_beta ** n_neg)) / (1.0 - effective_beta)
        eff_pos = (1.0 - (effective_beta ** n_pos)) / (1.0 - effective_beta)
        raw_w_neg = 1.0 / max(eff_neg, 1e-8)
        raw_w_pos = 1.0 / max(eff_pos, 1e-8)
        w_neg = 1.0
        w_pos = float(np.clip(raw_w_pos / raw_w_neg, 1.0, max_weight_cap))
    elif scheme == "power_balanced":
        w_neg = 1.0
        w_pos = float(np.clip(imbalance_ratio ** power_alpha, 1.0, max_weight_cap))
    else:
        raise ValueError(f"Skema bobot kelas tidak dikenali: {scheme}")

    weights = np.array([w_neg, w_pos], dtype=np.float32)
    info = {
        "n_neg": n_neg,
        "n_pos": n_pos,
        "imbalance_ratio": imbalance_ratio,
        "w_neg": float(w_neg),
        "w_pos": float(w_pos),
    }
    return weights, info


def build_class_weight_inspection_table(
    raw_splits_by_cat: Dict[str, Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]],
    schemes: Optional[List[str]] = None,
    max_weight_cap: float = 20.0,
) -> pd.DataFrame:
    """Mereproduksi Tabel 2 NB03 (`nb03_tabel_2_konfigurasi_bobot_imbalance.csv`)."""
    scheme_list = schemes or SCHEMES_TO_INSPECT
    rows = []
    for cat in FLARE_CATEGORIES:
        if cat not in raw_splits_by_cat:
            continue
        tr_df = raw_splits_by_cat[cat][0]
        y_raw = (tr_df["label"].astype(str).str.strip().str.lower() == "positive").to_numpy(dtype=np.int64)
        for sc_name in scheme_list:
            _, info = compute_imbalance_class_weights(y_raw, scheme=sc_name, max_weight_cap=max_weight_cap)
            rows.append(
                {
                    "Kelas": f">={cat}",
                    "Skema Bobot": sc_name,
                    "Train Negatif": info["n_neg"],
                    "Train Positif": info["n_pos"],
                    "Rasio Neg:Pos": round(info["imbalance_ratio"], 2),
                    "Bobot Negatif (w_0)": round(info["w_neg"], 3),
                    "Bobot Positif (w_1)": round(info["w_pos"], 3),
                }
            )
    return pd.DataFrame(rows)


def compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """
    Menghitung metrik klasifikasi deterministik sesuai Persamaan (1)-(5) Abduallah et al. (2023):
    Recall (TPR), Precision, ACC, BACC, dan TSS (TPR - FPR), beserta elemen confusion matrix.
    """
    yt = np.asarray(y_true, dtype=np.int64)
    yp = (np.asarray(y_prob, dtype=np.float64) >= threshold).astype(np.int64)

    tp = int(np.sum((yp == 1) & (yt == 1)))
    fp = int(np.sum((yp == 1) & (yt == 0)))
    tn = int(np.sum((yp == 0) & (yt == 0)))
    fn = int(np.sum((yp == 0) & (yt == 1)))

    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    tnr = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    tot = tp + tn + fp + fn
    acc = (tp + tn) / tot if tot > 0 else 0.0

    return {
        "Recall": float(tpr),
        "Precision": float(prec),
        "ACC": float(acc),
        "BACC": float(0.5 * (tpr + tnr)),
        "TSS": float(tpr - fpr),
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
        "Threshold": float(threshold),
    }


# Alias kompatibilitas tahap pendahuluan
compute_deterministic_metrics = compute_binary_metrics


def compute_brier_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> Dict[str, float]:
    """
    Menghitung Brier Score (BS) dan Brier Skill Score (BSS) sesuai Persamaan (6)-(7) Abduallah et al. (2023).
    """
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    bs = float(np.mean((yt - yp) ** 2))
    clim = float(np.mean((yt - float(np.mean(yt))) ** 2))
    return {"BS": bs, "BSS": float(1.0 - bs / clim) if clim > 1e-12 else 0.0}


# Alias kompatibilitas tahap pendahuluan
compute_probabilistic_metrics = compute_brier_metrics


def fit_isotonic_calibrator(
    val_prob: np.ndarray,
    val_true: np.ndarray,
):
    """Melatih kalibrator IsotonicRegression pada probabilitas validation set (bebas data leakage)."""
    from sklearn.isotonic import IsotonicRegression

    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    iso.fit(np.asarray(val_prob, dtype=np.float64), np.asarray(val_true, dtype=np.float64))
    return iso


def calibrate_probabilities_isotonic(
    val_prob: np.ndarray,
    val_true: np.ndarray,
    test_prob: np.ndarray,
):
    """Kalibrasi probabilitas menggunakan Isotonic Regression (fit pada validasi, transformasi pada uji)."""
    iso = fit_isotonic_calibrator(val_prob, val_true)
    calibrated_test_prob = iso.predict(np.asarray(test_prob, dtype=np.float64))
    return calibrated_test_prob, iso


def tune_threshold_on_validation(
    val_true: np.ndarray,
    val_prob: np.ndarray,
    min_thr: float = 0.05,
    max_thr: float = 0.90,
    num_steps: int = 171,
) -> float:
    """
    Mencari ambang probabilitas optimal pada probabilitas validasi terkalibrasi (NB03 Sel 16):
    grid 171 titik pada [0.05, 0.90] yang memaksimalkan `0.75 * TSS + 0.25 * ACC`.
    """
    best_thr, best_score = 0.50, -1e9
    for thr in np.linspace(min_thr, max_thr, num_steps):
        m = compute_binary_metrics(val_true, val_prob, float(thr))
        score = 0.75 * m["TSS"] + 0.25 * m["ACC"]
        if score > best_score:
            best_score = score
            best_thr = float(thr)
    return best_thr


def find_optimal_tss_threshold(
    val_true: np.ndarray,
    val_prob: np.ndarray,
    num_steps: int = 181,
) -> Tuple[float, float]:
    """Kompatibilitas tahap pendahuluan: mencari threshold pemaksimal TSS murni pada validation set."""
    thresholds = np.linspace(0.05, 0.95, num_steps)
    best_thr = 0.5
    best_tss = -1.0
    for thr in thresholds:
        m = compute_binary_metrics(val_true, val_prob, threshold=float(thr))
        if m["TSS"] > best_tss:
            best_tss = m["TSS"]
            best_thr = float(thr)
    return best_thr, best_tss


def attainment_status(val: float, target: float) -> Tuple[float, str]:
    """Menghitung persentase capaian terhadap target acuan dan label statusnya (NB03 Sel 16)."""
    pct = (val / target) * 100.0 if target > 0 else 0.0
    if pct >= 95.0:
        return float(pct), "Tercapai (>=95%)"
    if pct >= 90.0:
        return float(pct), "Mendekati (90-95%)"
    return float(pct), "Di Bawah Ambang (<90%)"


# Alias kompatibilitas tahap pendahuluan
compute_achievement_ratio = attainment_status
