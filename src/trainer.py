"""Training loop PyTorch dengan Focal Loss (Eksperimen 1), Early Stopping (Val TSS), dan Evaluasi Lengkap."""

import copy
import random
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .config import ExperimentConfig
from .metrics import (
    calibrate_probabilities_isotonic,
    compute_deterministic_metrics,
    compute_probabilistic_metrics,
    find_optimal_tss_threshold,
)


def set_seed(seed: int = 42) -> None:
    """Menetapkan random seed di Python, NumPy, dan PyTorch untuk reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class FocalLoss(nn.Module):
    """
    Focal Loss (Lin et al., 2017) untuk menangani class imbalance ekstrem pada solar flare >=M dan >=M5.0.
        FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    """

    def __init__(self, alpha: Optional[torch.Tensor] = None, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce_loss)
        focal_term = (1.0 - pt) ** self.gamma
        if self.alpha is not None:
            alpha_t = self.alpha.to(logits.device)[targets]
            loss = alpha_t * focal_term * ce_loss
        else:
            loss = focal_term * ce_loss
        return loss.mean()


@torch.no_grad()
def predict_probabilities(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Menghasilkan probabilitas Softmax kelas positif (flare) dan label asli."""
    model.eval()
    probs_list: List[np.ndarray] = []
    labels_list: List[np.ndarray] = []

    for x_batch, y_batch in loader:
        x_batch = x_batch.to(device, non_blocking=True)
        logits = model(x_batch)
        probs = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
        probs_list.append(probs)
        labels_list.append(y_batch.numpy())

    return np.concatenate(probs_list), np.concatenate(labels_list)


def train_and_evaluate(
    model: nn.Module,
    data_bundle: Dict[str, object],
    cfg: ExperimentConfig,
    device: Optional[torch.device] = None,
    tune_threshold: bool = False,
    verbose: bool = True,
) -> Dict[str, object]:
    """
    Melatih model, melakukan early stopping berdasarkan Validation TSS,
    dan mengevaluasi metrik deterministik + probabilistik (sebelum & sesudah Isotonic Calibration).
    """
    set_seed(cfg.seed)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = model.to(device)
    train_loader: DataLoader = data_bundle["train_loader"]
    val_loader: DataLoader = data_bundle["val_loader"]
    test_loader: DataLoader = data_bundle["test_loader"]

    # Hitung bobot kelas dari distribusi training (setelah/sebelum augmentasi)
    y_tr = data_bundle["y_train"]
    n_neg = max(int((y_tr == 0).sum()), 1)
    n_pos = max(int((y_tr == 1).sum()), 1)
    total = n_neg + n_pos
    class_weights = torch.tensor(
        [total / (2.0 * n_neg), total / (2.0 * n_pos)],
        dtype=torch.float32,
        device=device,
    )

    if cfg.loss_type == "focal":
        criterion = FocalLoss(
            alpha=class_weights if cfg.use_class_weights else None,
            gamma=cfg.focal_gamma,
        )
    else:
        criterion = nn.CrossEntropyLoss(
            weight=class_weights if cfg.use_class_weights else None
        )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )

    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs, eta_min=1e-5)
        if cfg.use_cosine_scheduler
        else torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)
    )

    use_amp = device.type == "cuda"
    use_bf16 = use_amp and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    if use_amp and not use_bf16:
        scaler = (
            torch.amp.GradScaler("cuda", enabled=True)
            if hasattr(torch.amp, "GradScaler")
            else torch.cuda.amp.GradScaler(enabled=True)
        )
    else:
        scaler = None

    history = {"train_loss": [], "val_tss": [], "val_bacc": [], "val_bs": []}
    best_val_tss = -1.0
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    start_time = time.time()

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running_loss = 0.0
        total_samples = 0

        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(device, non_blocking=True)
            y_batch = y_batch.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            if use_amp:
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=True):
                    logits = model(x_batch)
                    loss = criterion(logits, y_batch)

                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
            else:
                logits = model(x_batch)
                loss = criterion(logits, y_batch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            bs = y_batch.size(0)
            running_loss += loss.item() * bs
            total_samples += bs

        avg_loss = running_loss / max(total_samples, 1)
        val_prob, val_true = predict_probabilities(model, val_loader, device)
        val_det = compute_deterministic_metrics(val_true, val_prob, threshold=0.5)
        val_prob_m = compute_probabilistic_metrics(val_true, val_prob)

        history["train_loss"].append(avg_loss)
        history["val_tss"].append(val_det["TSS"])
        history["val_bacc"].append(val_det["BACC"])
        history["val_bs"].append(val_prob_m["BS"])

        if cfg.use_cosine_scheduler:
            scheduler.step()
        else:
            scheduler.step(val_det["TSS"])

        if val_det["TSS"] > best_val_tss:
            best_val_tss = val_det["TSS"]
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1

        if verbose and (epoch == 1 or epoch % 5 == 0 or epoch == cfg.epochs or no_improve == 0):
            print(
                f"  Epoch {epoch:02d}/{cfg.epochs:02d} | "
                f"Loss: {avg_loss:.4f} | "
                f"Val TSS: {val_det['TSS']:.4f} | "
                f"Val BACC: {val_det['BACC']:.4f} | "
                f"Val BS: {val_prob_m['BS']:.4f}"
            )

        if no_improve >= cfg.patience:
            if verbose:
                print(f"  Early stopping pada epoch {epoch} (best Val TSS = {best_val_tss:.4f})")
            break

    elapsed = time.time() - start_time
    model.load_state_dict(best_state)

    # Evaluasi final pada validation & test set
    val_prob, val_true = predict_probabilities(model, val_loader, device)
    test_prob, test_true = predict_probabilities(model, test_loader, device)

    # Kalibrasi Isotonic Regression (Section 'Probabilistic forecasting with calibration', hal. 4)
    test_prob_cal, iso_model = calibrate_probabilities_isotonic(val_prob, val_true, test_prob)

    threshold = 0.5
    if tune_threshold:
        threshold, _ = find_optimal_tss_threshold(val_true, val_prob)

    test_det = compute_deterministic_metrics(test_true, test_prob, threshold=threshold)
    test_prob_uncal = compute_probabilistic_metrics(test_true, test_prob)
    test_prob_cal_m = compute_probabilistic_metrics(test_true, test_prob_cal)

    return {
        "model": model,
        "isotonic_calibrator": iso_model,
        "history": history,
        "elapsed_sec": elapsed,
        "best_val_tss": best_val_tss,
        "test_deterministic": test_det,
        "test_prob_uncalibrated": test_prob_uncal,  # SolarFlareNet-C
        "test_prob_calibrated": test_prob_cal_m,    # SolarFlareNet (calibrated)
        "test_y_true": test_true,
        "test_y_prob": test_prob,
        "test_y_prob_cal": test_prob_cal,
    }
