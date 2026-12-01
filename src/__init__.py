"""SolarFlareNet PyTorch Reimplementation Package (Tugas Besar Deep Learning ITERA)."""

from .config import (
    SHARP_9_FEATURES,
    PAPER_TARGETS_24H,
    PAPER_PROB_TARGETS_24H,
    LIU2019_TARGETS_24H,
    ExperimentConfig,
)
from .dataset import (
    load_flare_splits,
    build_ar_sequences,
    apply_gwn_augmentation,
    SolarFlareSequenceDataset,
    prepare_dataloaders,
)
from .models import (
    TransformerEncoderBlock,
    SolarFlareNet,
    SolarFlareNetPlus,
    build_model,
)
from .metrics import (
    compute_deterministic_metrics,
    compute_probabilistic_metrics,
    calibrate_probabilities_isotonic,
    find_optimal_tss_threshold,
    compute_achievement_ratio,
)
from .trainer import (
    FocalLoss,
    train_and_evaluate,
)

__all__ = [
    "SHARP_9_FEATURES",
    "PAPER_TARGETS_24H",
    "PAPER_PROB_TARGETS_24H",
    "LIU2019_TARGETS_24H",
    "ExperimentConfig",
    "load_flare_splits",
    "build_ar_sequences",
    "apply_gwn_augmentation",
    "SolarFlareSequenceDataset",
    "prepare_dataloaders",
    "TransformerEncoderBlock",
    "SolarFlareNet",
    "SolarFlareNetPlus",
    "build_model",
    "compute_deterministic_metrics",
    "compute_probabilistic_metrics",
    "calibrate_probabilities_isotonic",
    "find_optimal_tss_threshold",
    "compute_achievement_ratio",
    "FocalLoss",
    "train_and_evaluate",
]
