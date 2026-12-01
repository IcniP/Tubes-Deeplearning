"""Konfigurasi global, daftar fitur SHARP, dan target performa paper SolarFlareNet."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List


# 9 Parameter Magnetik SHARP sesuai Table 4 paper Abduallah et al. (2023)
SHARP_9_FEATURES: List[str] = [
    "TOTUSJH",  # Total unsigned current helicity
    "TOTUSJZ",  # Total unsigned vertical current
    "USFLUX",   # Total unsigned flux
    "MEANALP",  # Mean characteristic twist parameter, alpha
    "R_VALUE",  # Sum of flux near polarity inversion line
    "TOTPOT",   # Total photospheric magnetic free energy density
    "SAVNCPP",  # Sum of the modulus of the net current per polarity
    "AREA_ACR", # Area of strong field pixels in the active region
    "ABSNJZH",  # Absolute value of the net current helicity
]

# Metadata kolom non-fitur pada dataset NJIT (Liu et al., 2019)
META_COLUMNS: List[str] = ["label", "flare", "timestamp", "NOAA", "HARP"]

# Target metrik deterministik 24-jam dari Table 1 paper Abduallah et al. (2023) - SolarFlareNet
PAPER_TARGETS_24H: Dict[str, Dict[str, float]] = {
    "M5": {"Recall": 0.853, "Precision": 0.977, "ACC": 0.964, "BACC": 0.926, "TSS": 0.818},
    "M":  {"Recall": 0.842, "Precision": 0.848, "ACC": 0.928, "BACC": 0.919, "TSS": 0.839},
    "C":  {"Recall": 0.891, "Precision": 0.949, "ACC": 0.915, "BACC": 0.917, "TSS": 0.835},
}

# Target metrik probabilistik 24-jam dari Table 3 paper Abduallah et al. (2023)
PAPER_PROB_TARGETS_24H: Dict[str, Dict[str, float]] = {
    "M5": {"BS": 0.226, "BSS": 0.584, "BS_uncal": 0.263, "BSS_uncal": 0.504},
    "M":  {"BS": 0.244, "BSS": 0.521, "BS_uncal": 0.281, "BSS_uncal": 0.491},
    "C":  {"BS": 0.285, "BSS": 0.409, "BS_uncal": 0.313, "BSS_uncal": 0.349},
}

# Pembanding langsung Liu et al. (2019) pada dataset NJIT yang sama (Table 1 paper)
LIU2019_TARGETS_24H: Dict[str, Dict[str, float]] = {
    "M5": {"Recall": 0.960, "Precision": 0.048, "ACC": 0.921, "BACC": 0.940, "TSS": 0.881},
    "M":  {"Recall": 0.885, "Precision": 0.222, "ACC": 0.907, "BACC": 0.896, "TSS": 0.792},
    "C":  {"Recall": 0.773, "Precision": 0.541, "ACC": 0.826, "BACC": 0.806, "TSS": 0.612},
}


@dataclass
class ExperimentConfig:
    """Konfigurasi eksperimen tunggal untuk reproducibility."""

    project_root: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent)
    flare_class: str = "C"           # "C", "M", atau "M5"
    feature_mode: str = "sharp9"     # "sharp9" (sesuai paper) atau "all40" (eksperimen fitur)
    seq_len: int = 10                # m = 10 sesuai Section "The SolarFlareNet architecture"
    model_variant: str = "SolarFlareNet"  # SolarFlareNet, -Conv, -L, -ConvL, -T, atau SolarFlareNetPlus

    # Arsitektur
    d_model: int = 64                # Dimensi internal Conv1D / LSTM / MHA (kelipatan 4)
    num_heads: int = 4               # 4 attention heads sesuai paper (halaman 8)
    num_tebs: int = 4                # 4 Transformer Encoder Blocks sesuai paper (halaman 8)
    dropout: float = 0.2

    # Augmentasi Gaussian White Noise (GWN) sesuai Section "Data augmentation" (halaman 7)
    use_gwn_augmentation: bool = True
    gwn_std_ratio: float = 0.05      # 5% dari standar deviasi fitur
    max_augment_ratio: float = 1.0   # Target rasio positif:negatif setelah augmentasi (1.0 = seimbang)

    # Training
    loss_type: str = "ce"            # "ce" (CrossEntropy baseline) atau "focal" (Eksperimen 1)
    use_class_weights: bool = True
    focal_gamma: float = 2.0
    batch_size: int = 256
    epochs: int = 25
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4       # L2 regularization pada LSTM & seluruh bobot
    patience: int = 6                # Early stopping patience berdasarkan validation TSS
    use_cosine_scheduler: bool = False
    seed: int = 42

    @property
    def data_dir(self) -> Path:
        return self.project_root / "data" / "raw" / self.flare_class

    @property
    def results_dir(self) -> Path:
        out = self.project_root / "results"
        out.mkdir(parents=True, exist_ok=True)
        return out
