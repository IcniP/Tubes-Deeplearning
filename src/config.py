"""Konfigurasi global, daftar parameter SHARP, konstanta dataset NJIT LSTMpredict,
target performa paper SolarFlareNet (Abduallah et al., 2023) & Liu et al. (2019),
serta dataclass `ImbalanceModelConfig` selaras Notebook 03.

Penanggung Jawab Modul (Commit PIC): Dzaky Pramadhani (123140208)
"""

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple
from urllib.parse import urljoin


# Kategori suar matahari 24 jam ke depan pada dataset NJIT LSTMpredict
FLARE_CATEGORIES: List[str] = ["C", "M", "M5"]

# 9 Parameter Magnetik SHARP sesuai Table 4 paper Abduallah et al. (2023)
SHARP_MAGNETIC_FEATURES: List[str] = [
    "TOTUSJH",   # Total unsigned current helicity
    "TOTUSJZ",   # Total unsigned vertical current
    "USFLUX",    # Total unsigned magnetic flux
    "MEANALP",   # Mean characteristic twist parameter (alpha)
    "R_VALUE",   # Sum of flux near polarity inversion line
    "TOTPOT",    # Total photospheric magnetic free energy density
    "SAVNCPP",   # Sum of modulus of net current per polarity
    "AREA_ACR",  # Area of strong magnetic field pixels in AR
    "ABSNJZH",   # Absolute value of net current helicity
]
# Alias kompatibilitas tahap pendahuluan
SHARP_9_FEATURES: List[str] = SHARP_MAGNETIC_FEATURES

# Metadata kolom non-fitur pada dataset NJIT (Liu et al., 2019)
NON_FEATURE_COLUMNS: List[str] = ["label", "flare", "timestamp", "NOAA", "HARP"]
META_COLUMNS: List[str] = NON_FEATURE_COLUMNS

# Jumlah fitur terpenting per kelas sesuai abstrak & Figures 5-7 laman NJIT LSTMpredict
NJIT_OPTIMAL_TOP_K: Dict[str, int] = {"C": 14, "M": 22, "M5": 20}

# Skema bobot kelas dan kandidat transformasi non-linear yang dievaluasi di Notebook 03
SCHEMES_TO_INSPECT: List[str] = [
    "unweighted",
    "power_balanced",
    "effective_number",
    "inverse_balanced",
]
TRANSFORM_CANDIDATES: List[Tuple[str, str]] = [
    ("1. Min-Max Linear Biasa", "minmax"),
    ("2. Signed Log1p + Min-Max", "signed_log_minmax"),
    ("3. Yeo-Johnson + Min-Max", "yeo_johnson_minmax"),
]

# Konstanta pengunduhan resmi dataset NJIT LSTMpredict (Table 2)
EXPECTED_RAW_CSVS: List[str] = ["training.csv", "validation.csv", "testing.csv"]
EXPECTED_NORM_CSVS: List[str] = [
    "normalized_training.csv",
    "normalized_validation.csv",
    "normalized_testing.csv",
]
ALL_NJIT_CSVS: List[str] = EXPECTED_RAW_CSVS + EXPECTED_NORM_CSVS
NJIT_PORTAL_URL: str = "https://web.njit.edu/~wangj/LSTMpredict/"
NJIT_ARCHIVE_URLS: Dict[str, str] = {
    "C": urljoin(NJIT_PORTAL_URL, "C.zip"),
    "M": urljoin(NJIT_PORTAL_URL, "M.zip"),
    "M5": urljoin(NJIT_PORTAL_URL, "M5.zip"),
}
NJIT_README_URL: str = urljoin(NJIT_PORTAL_URL, "Table2README.txt")

# Target metrik deterministik 24-jam dari Table 1 paper Abduallah et al. (2023) - SolarFlareNet
PAPER_2023_TARGETS_24H: Dict[str, Dict[str, float]] = {
    "C":  {"Recall": 0.891, "Precision": 0.949, "ACC": 0.915, "BACC": 0.917, "TSS": 0.835},
    "M":  {"Recall": 0.842, "Precision": 0.848, "ACC": 0.928, "BACC": 0.919, "TSS": 0.839},
    "M5": {"Recall": 0.853, "Precision": 0.977, "ACC": 0.964, "BACC": 0.926, "TSS": 0.818},
}
PAPER_TARGETS_24H: Dict[str, Dict[str, float]] = PAPER_2023_TARGETS_24H

# Target metrik probabilistik 24-jam dari Table 3 paper Abduallah et al. (2023)
PAPER_2023_PROB_TARGETS_24H: Dict[str, Dict[str, float]] = {
    "C":  {"BS": 0.285, "BSS": 0.409, "BS_uncal": 0.313, "BSS_uncal": 0.349},
    "M":  {"BS": 0.244, "BSS": 0.521, "BS_uncal": 0.281, "BSS_uncal": 0.491},
    "M5": {"BS": 0.226, "BSS": 0.584, "BS_uncal": 0.263, "BSS_uncal": 0.504},
}
PAPER_PROB_TARGETS_24H: Dict[str, Dict[str, float]] = PAPER_2023_PROB_TARGETS_24H

# Pembanding langsung Liu et al. (2019) pada dataset NJIT yang sama (Table 1 paper)
LIU_2019_NJIT_TARGETS_24H: Dict[str, Dict[str, float]] = {
    "C":  {"Recall": 0.773, "Precision": 0.541, "ACC": 0.826, "BACC": 0.806, "TSS": 0.612},
    "M":  {"Recall": 0.885, "Precision": 0.222, "ACC": 0.907, "BACC": 0.896, "TSS": 0.792},
    "M5": {"Recall": 0.960, "Precision": 0.048, "ACC": 0.921, "BACC": 0.940, "TSS": 0.881},
}
LIU2019_TARGETS_24H: Dict[str, Dict[str, float]] = LIU_2019_NJIT_TARGETS_24H


@dataclass
class ImbalanceModelConfig:
    """Konfigurasi eksperimen utama SolarFlareNet berbobot kelas & transformasi non-linear (NB03)."""

    project_root: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent)
    flare_category: str = "C"                      # "C", "M", atau "M5"
    feature_mode: str = "njit_top_k"               # "njit_top_k" (14/22/20), "sharp9", atau "all40"
    scaling_method: str = "signed_log_minmax"      # "minmax", "signed_log_minmax", atau "yeo_johnson_minmax"
    append_temporal_deltas: bool = True
    window_length: int = 10
    max_gap_hours: float = 1.5

    # Pengaturan Augmentasi GWN & Bobot Kelas (Class Weighting)
    use_gwn_augmentation: bool = True
    gwn_noise_std_ratio: float = 0.05
    gwn_target_pos_neg_ratio: float = 0.20         # Moderat agar bobot loss bekerja efektif tanpa over-duplikasi
    gwn_max_pos_multiplier: float = 3.5
    class_weight_scheme: str = "power_balanced"    # "unweighted", "inverse_balanced", "effective_number", "power_balanced"
    power_weight_alpha: float = 0.65
    effective_weight_beta: float = 0.9995
    max_class_weight_cap: float = 15.0
    loss_type: str = "weighted_focal"              # "weighted_ce" atau "weighted_focal"
    focal_gamma: float = 1.5
    label_smoothing: float = 0.02

    # Arsitektur SolarFlareNet (Adaptasi Notebook 03 berbasis Figure 3 Paper)
    embedding_dim: int = 32
    attention_heads: int = 4
    encoder_blocks: int = 4
    dropout_rate: float = 0.25

    # Optimasi, Best-Epoch Search, & Ekspor Model
    batch_size: int = 256
    max_epochs: int = 200
    min_epochs: int = 12
    warmup_epochs: int = 3
    learning_rate: float = 1.2e-3
    min_learning_rate: float = 1e-5
    lr_reduce_factor: float = 0.5
    lr_reduce_patience: int = 5
    early_stop_patience: int = 16
    min_score_delta: float = 1e-4
    rollback_on_lr_decay: bool = True
    online_noise_std: float = 0.015
    weight_decay: float = 5e-4
    seed: int = 42
    export_joblib: bool = True

    @property
    def raw_data_root(self) -> Path:
        return Path(self.project_root) / "data" / "raw"

    @property
    def category_data_dir(self) -> Path:
        return self.raw_data_root / self.flare_category

    @property
    def results_dir(self) -> Path:
        out = Path(self.project_root) / "results"
        out.mkdir(parents=True, exist_ok=True)
        return out

    @property
    def default_joblib_path(self) -> Path:
        return self.results_dir / f"nb03_solarflarenet_weighted_{self.flare_category}.joblib"

    @property
    def default_pt_path(self) -> Path:
        return self.results_dir / f"nb03_solarflarenet_weighted_{self.flare_category}.pt"

    def to_serializable_dict(self) -> Dict[str, object]:
        raw = asdict(self)
        return {k: (str(v) if isinstance(v, Path) else v) for k, v in raw.items()}


@dataclass
class ExperimentConfig:
    """Konfigurasi eksperimen tahap pendahuluan (kompatibilitas arsip Notebook 01)."""

    project_root: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent)
    flare_class: str = "C"
    feature_mode: str = "sharp9"
    seq_len: int = 10
    model_variant: str = "SolarFlareNet"

    d_model: int = 64
    num_heads: int = 4
    num_tebs: int = 4
    dropout: float = 0.2

    use_gwn_augmentation: bool = True
    gwn_std_ratio: float = 0.05
    max_augment_ratio: float = 1.0

    loss_type: str = "ce"
    use_class_weights: bool = True
    focal_gamma: float = 2.0
    batch_size: int = 256
    epochs: int = 25
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 6
    use_cosine_scheduler: bool = False
    seed: int = 42

    @property
    def data_dir(self) -> Path:
        return Path(self.project_root) / "data" / "raw" / self.flare_class

    @property
    def results_dir(self) -> Path:
        out = Path(self.project_root) / "results"
        out.mkdir(parents=True, exist_ok=True)
        return out

    def to_serializable_dict(self) -> Dict[str, object]:
        raw = asdict(self)
        return {k: (str(v) if isinstance(v, Path) else v) for k, v in raw.items()}
