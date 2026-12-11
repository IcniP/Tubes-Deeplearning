"""Pipeline data: Min-Max Normalization (Eq. 8), AR Time-Series Windowing (m=10) + Zero-Padding, dan GWN Augmentation."""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from .config import META_COLUMNS, SHARP_9_FEATURES


def get_feature_columns(df: pd.DataFrame, feature_mode: str = "sharp9") -> List[str]:
    """Mengembalikan daftar kolom fitur yang digunakan ('sharp9' atau 'all40')."""
    if feature_mode == "sharp9":
        missing = [c for c in SHARP_9_FEATURES if c not in df.columns]
        if missing:
            raise ValueError(f"Kolom SHARP-9 tidak ditemukan di CSV: {missing}")
        return list(SHARP_9_FEATURES)
    elif feature_mode == "all40":
        return [c for c in df.columns if c not in META_COLUMNS]
    else:
        raise ValueError(f"feature_mode tidak dikenal: {feature_mode}. Gunakan 'sharp9' atau 'all40'.")


def minmax_normalize_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: List[str],
    eps: float = 1e-8,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    """
    Min-Max Normalization sesuai Persamaan (8) Abduallah et al. (2023):
        q_i^k = (p_i^k - min_i) / (max_i - min_i)
    Parameter min dan max HANYA dihitung dari training set untuk mencegah data leakage.
    """
    train_vals = train_df[feature_cols].to_numpy(dtype=np.float32)
    f_min = np.min(train_vals, axis=0)
    f_max = np.max(train_vals, axis=0)
    denom = np.where((f_max - f_min) < eps, 1.0, f_max - f_min)

    def _transform(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        vals = out[feature_cols].to_numpy(dtype=np.float32)
        normed = (vals - f_min) / denom
        # Clip ringan agar nilai ekstrim pada test set tetap stabil secara numerik
        out[feature_cols] = np.clip(normed, -0.5, 1.5)
        return out

    return _transform(train_df), _transform(val_df), _transform(test_df), f_min, f_max


def build_ar_sequences(
    df: pd.DataFrame,
    feature_cols: List[str],
    seq_len: int = 10,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Membentuk window time-series [x_{t-m+1}, ..., x_t] per Active Region (NOAA).
    Sesuai Section 'Data labeling' (halaman 6-7):
    - Data diurutkan per NOAA AR berdasarkan timestamp.
    - Jika panjang historis di awal AR < seq_len (m=10), digunakan zero-padding di sebelah kiri
      SETELAH normalisasi agar zero-padding tidak mempengaruhi proses normalisasi.
    """
    df_sorted = df.sort_values(["NOAA", "timestamp"]).reset_index(drop=True)
    num_samples = len(df_sorted)
    num_features = len(feature_cols)

    X = np.zeros((num_samples, seq_len, num_features), dtype=np.float32)
    y = (df_sorted["label"].astype(str).str.strip().str.lower() == "positive").to_numpy(dtype=np.int64)

    feats = df_sorted[feature_cols].to_numpy(dtype=np.float32)
    noaa_ids = df_sorted["NOAA"].to_numpy()

    # Cari batas indeks tiap Active Region (vectorized / sangat cepat)
    change_idx = np.flatnonzero(noaa_ids[1:] != noaa_ids[:-1]) + 1
    starts = np.concatenate(([0], change_idx))
    ends = np.concatenate((change_idx, [num_samples]))

    for s, e in zip(starts, ends):
        ar_feats = feats[s:e]
        ar_len = e - s
        # Pad seq_len - 1 baris nol di atas (left zero-padding setelah normalisasi)
        padded = np.vstack([np.zeros((seq_len - 1, num_features), dtype=np.float32), ar_feats])
        # Sliding window sepanjang ar_len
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
    """
    Gaussian White Noise (GWN) Data Augmentation sesuai Section 'Data augmentation' (halaman 7):
    - Noise acak stasioner dengan mean = 0 dan std = 5% (0.05) dari standar deviasi fitur.
    - HANYA diterapkan pada kelas minoritas (Positive) selama training.
    - Data validasi dan pengujian TIDAK pernah diaugmentasi.
    """
    pos_idx = np.flatnonzero(y_train == 1)
    neg_idx = np.flatnonzero(y_train == 0)
    n_pos, n_neg = len(pos_idx), len(neg_idx)

    if n_pos == 0 or n_pos >= int(n_neg * max_augment_ratio):
        return X_train, y_train

    target_pos = int(n_neg * max_augment_ratio)
    n_to_generate = target_pos - n_pos

    rng = np.random.default_rng(seed)
    # Hitung standar deviasi per fitur dari data training asli
    feat_std = np.std(X_train, axis=(0, 1), keepdims=True).astype(np.float32)
    noise_std = feat_std * std_ratio

    sampled_idx = rng.choice(pos_idx, size=n_to_generate, replace=True)
    X_pos_sampled = X_train[sampled_idx]
    noise = rng.normal(loc=0.0, scale=1.0, size=X_pos_sampled.shape).astype(np.float32) * noise_std

    # Jangan tambahkan noise pada langkah zero-padding (baris yang seluruh fiturnya 0)
    non_pad_mask = (np.abs(X_pos_sampled).sum(axis=-1, keepdims=True) > 0).astype(np.float32)
    X_aug = X_pos_sampled + noise * non_pad_mask
    y_aug = np.ones(n_to_generate, dtype=np.int64)

    X_out = np.concatenate([X_train, X_aug], axis=0)
    y_out = np.concatenate([y_train, y_aug], axis=0)

    # Acak urutan data training
    perm = rng.permutation(len(y_out))
    return X_out[perm], y_out[perm]


class SolarFlareSequenceDataset(Dataset):
    """PyTorch Dataset untuk sequence parameter SHARP berdimensi (m, F)."""

    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.from_numpy(X).float()
        self.y = torch.from_numpy(y).long()

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx]


def load_flare_splits(data_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Memuat training.csv, validation.csv, dan testing.csv dari direktori kelas (C, M, atau M5)."""
    train_df = pd.read_csv(data_dir / "training.csv")
    val_df = pd.read_csv(data_dir / "validation.csv")
    test_df = pd.read_csv(data_dir / "testing.csv")
    return train_df, val_df, test_df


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
    """Pipeline lengkap: load CSV -> Min-Max -> Sequence m=10 + Zero-Padding -> GWN -> DataLoader."""
    train_df, val_df, test_df = load_flare_splits(data_dir)
    feature_cols = get_feature_columns(train_df, feature_mode)

    train_norm, val_norm, test_norm, f_min, f_max = minmax_normalize_splits(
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

    train_loader = DataLoader(
        SolarFlareSequenceDataset(X_train, y_train),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=use_pin,
        persistent_workers=use_persistent,
    )
    val_loader = DataLoader(
        SolarFlareSequenceDataset(X_val, y_val),
        batch_size=batch_size * 2,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_pin,
        persistent_workers=use_persistent,
    )
    test_loader = DataLoader(
        SolarFlareSequenceDataset(X_test, y_test),
        batch_size=batch_size * 2,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_pin,
        persistent_workers=use_persistent,
    )

    return {
        "train_loader": train_loader,
        "val_loader": val_loader,
        "test_loader": test_loader,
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
