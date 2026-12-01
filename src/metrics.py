"""Metrik evaluasi deterministik (Eq. 1-5), probabilistik (Eq. 6-7), Isotonic Calibration, dan Capaian Tugas Besar."""

from typing import Dict, Tuple

import numpy as np
from sklearn.isotonic import IsotonicRegression


def compute_deterministic_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """
    Menghitung metrik klasifikasi deterministik sesuai Persamaan (1)-(5) Abduallah et al. (2023):
    - Recall    = TP / (TP + FN)
    - Precision = TP / (TP + FP)
    - ACC       = (TP + TN) / (TP + FP + TN + FN)
    - BACC      = 0.5 * (TP / (TP + FN) + TN / (TN + FP))
    - TSS       = TP / (TP + FN) - FP / (FP + TN)   [Metrik utama prediksi solar flare]
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = (np.asarray(y_prob, dtype=np.float64) >= threshold).astype(np.int64)

    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))

    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    tnr = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    recall = tpr
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    acc = (tp + tn) / (tp + fp + tn + fn) if (tp + fp + tn + fn) > 0 else 0.0
    bacc = 0.5 * (tpr + tnr)
    tss = tpr - fpr

    return {
        "Recall": float(recall),
        "Precision": float(precision),
        "ACC": float(acc),
        "BACC": float(bacc),
        "TSS": float(tss),
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
        "Threshold": float(threshold),
    }


def compute_probabilistic_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> Dict[str, float]:
    """
    Menghitung Brier Score (BS) dan Brier Skill Score (BSS) sesuai Persamaan (6)-(7) Abduallah et al. (2023):
    - BS  = (1 / N) * sum((y_i - y_hat_i)^2)    [0 = sempurna]
    - BSS = 1 - BS / ((1 / N) * sum((y_i - y_bar)^2))  [1 = sempurna]
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)

    bs = float(np.mean((y_true - y_prob) ** 2))
    y_bar = float(np.mean(y_true))
    climatology = float(np.mean((y_true - y_bar) ** 2))
    bss = float(1.0 - bs / climatology) if climatology > 1e-12 else 0.0

    return {"BS": bs, "BSS": bss}


def calibrate_probabilities_isotonic(
    val_prob: np.ndarray,
    val_true: np.ndarray,
    test_prob: np.ndarray,
) -> Tuple[np.ndarray, IsotonicRegression]:
    """
    Kalibrasi probabilitas menggunakan Isotonic Regression sesuai Section
    'Probabilistic forecasting with calibration' (halaman 4).
    Model kalibrasi di-fit pada probabilitas validation set agar tidak terjadi data leakage ke test set.
    """
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    iso.fit(np.asarray(val_prob, dtype=np.float64), np.asarray(val_true, dtype=np.float64))
    calibrated_test_prob = iso.predict(np.asarray(test_prob, dtype=np.float64))
    return calibrated_test_prob, iso


def find_optimal_tss_threshold(
    val_true: np.ndarray,
    val_prob: np.ndarray,
    num_steps: int = 181,
) -> Tuple[float, float]:
    """Mencari threshold probabilitas terbaik pada validation set untuk memaksimalkan TSS (Eksperimen 3)."""
    thresholds = np.linspace(0.05, 0.95, num_steps)
    best_thr = 0.5
    best_tss = -1.0
    for thr in thresholds:
        m = compute_deterministic_metrics(val_true, val_prob, threshold=float(thr))
        if m["TSS"] > best_tss:
            best_tss = m["TSS"]
            best_thr = float(thr)
    return best_thr, best_tss


def compute_achievement_ratio(achieved: float, paper_target: float) -> Tuple[float, str]:
    """
    Menghitung Capaian sesuai Tabel 1 Spesifikasi Tugas Besar Deep Learning ITERA:
        Capaian = hasil / angka_paper
    - >= 95%       : Tercapai (Nilai komponen reproduksi maksimal 100%)
    - 90% - < 95%  : Mendekati (Maksimal 85%)
    - < 90%        : Belum mencapai ambang (Maksimal 60%; wajib analisis selisih)
    """
    ratio = (achieved / paper_target) * 100.0 if paper_target > 0 else 0.0
    if ratio >= 95.0:
        status = "Tercapai (>=95%)"
    elif ratio >= 90.0:
        status = "Mendekati (90-95%)"
    else:
        status = "Belum mencapai ambang (<90%)"
    return float(ratio), status
