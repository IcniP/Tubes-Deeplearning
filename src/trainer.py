"""Training loop, Focal Loss berbobot kelas, orchestrator eksperimen Notebook 03, & dukungan ekspor `.joblib`.

PIC Modul: Muhammad Bimastiar (123140211)
Mengimplementasikan mesin pelatihan PyTorch dari Notebook 03 (Warmup, Online Noise, BF16/FP16 AMP,
EMA ReduceLROnPlateau, Checkpoint Rollback, Isotonic Calibration, & Validasi Threshold) sekaligus
mempertahankan fungsi train_and_evaluate tahap pendahuluan.
"""

import copy
import gc
from pathlib import Path
import random
import time
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .config import (
    ExperimentConfig,
    FLARE_CATEGORIES,
    ImbalanceModelConfig,
    LIU_2019_NJIT_TARGETS_24H,
    PAPER_2023_PROB_TARGETS_24H,
    PAPER_2023_TARGETS_24H,
    TRANSFORM_CANDIDATES,
)
from .dataset import prepare_imbalance_dataloaders, prepare_njit_lstmpredict_dataset, read_njit_splits
from .export import export_solarflarenet_joblib
from .metrics import (
    attainment_status,
    calibrate_probabilities_isotonic,
    compute_binary_metrics,
    compute_brier_metrics,
    compute_deterministic_metrics,
    compute_probabilistic_metrics,
    find_optimal_tss_threshold,
    fit_isotonic_calibrator,
    tune_threshold_on_validation,
)
from .models import SolarFlareNet


def set_all_seeds(seed: int = 42) -> None:
    """Menetapkan random seed pada Python, NumPy, dan PyTorch untuk reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# Alias kompatibilitas tahap pendahuluan
set_seed = set_all_seeds


def configure_compute_device() -> torch.device:
    """Mendeteksi GPU/CPU serta mengaktifkan optimasi TF32 dan cuDNN benchmark pada CUDA."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")
    return device


class ClassWeightedFocalLoss(nn.Module):
    """Focal Loss dengan injeksi vektor bobot kelas [w_neg, w_pos] & label smoothing (Sel 16 NB03)."""

    def __init__(
        self,
        class_weights: torch.Tensor,
        gamma: float = 1.5,
        label_smoothing: float = 0.02,
    ):
        super().__init__()
        self.class_weights = class_weights
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, targets, reduction="none", label_smoothing=self.label_smoothing)
        pt = torch.softmax(logits, dim=-1).gather(1, targets.unsqueeze(1)).squeeze(1).clamp(1e-6, 1.0)
        sample_weights = self.class_weights.to(logits.device)[targets]
        return (sample_weights * ((1.0 - pt) ** self.gamma) * ce).mean()


class FocalLoss(nn.Module):
    """Focal Loss (Lin et al., 2017) tahap pendahuluan untuk kompatibilitas arsip Notebook 01."""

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
def predict_probs(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Menghasilkan probabilitas kelas positif (float32 aman BF16) dan label asli."""
    model.eval()
    p_list: List[np.ndarray] = []
    y_list: List[np.ndarray] = []
    for bx, by in loader:
        bx = bx.to(device, non_blocking=True)
        logits = model(bx)
        p_list.append(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy())
        y_list.append(by.numpy())
    return np.concatenate(p_list), np.concatenate(y_list)


# Alias kompatibilitas tahap pendahuluan
predict_probabilities = predict_probs


def train_class_weighted_solarflarenet(
    bundle: Dict[str, object],
    cfg: ImbalanceModelConfig,
    device: Optional[torch.device] = None,
    verbose: bool = True,
    export_joblib_path: Optional[Union[str, Path]] = None,
    export_pt_path: Optional[Union[str, Path]] = None,
) -> Dict[str, object]:
    """
    Mesin pelatihan utama Notebook 03:
    AdamW -> Linear Warmup -> Online Minibatch Noise (0.015 non-padding) -> AMP (BF16/FP16) ->
    Skor Komposit (0.55 TSS + 0.20 ACC + 0.25 AUC) -> EMA ReduceLROnPlateau + Rollback ->
    IsotonicRegression (Val) -> Tuning Threshold 171 titik (0.75 TSS + 0.25 ACC) -> Test Eval & Ekspor Joblib.
    """
    set_all_seeds(cfg.seed)
    target_device = device if device is not None else configure_compute_device()

    model = SolarFlareNet(
        input_dim=int(bundle["input_dim"]),
        embed_dim=cfg.embedding_dim,
        num_heads=cfg.attention_heads,
        num_blocks=cfg.encoder_blocks,
        dropout=cfg.dropout_rate,
    ).to(target_device)

    weights_tensor = torch.tensor(bundle["class_weights"], dtype=torch.float32, device=target_device)
    if cfg.loss_type == "weighted_focal":
        criterion: nn.Module = ClassWeightedFocalLoss(
            weights_tensor, gamma=cfg.focal_gamma, label_smoothing=cfg.label_smoothing
        )
    else:
        criterion = nn.CrossEntropyLoss(weight=weights_tensor, label_smoothing=cfg.label_smoothing)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=cfg.lr_reduce_factor,
        patience=cfg.lr_reduce_patience,
        threshold=cfg.min_score_delta,
        threshold_mode="abs",
        min_lr=cfg.min_learning_rate,
    )

    use_amp = target_device.type == "cuda"
    use_bf16 = use_amp and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = None
    if use_amp and not use_bf16:
        scaler = (
            torch.amp.GradScaler("cuda", enabled=True)
            if hasattr(torch.amp, "GradScaler")
            else torch.cuda.amp.GradScaler(enabled=True)
        )

    history: Dict[str, List[float]] = {
        "train_loss": [], "val_acc": [], "val_bacc": [], "val_tss": [], "val_auc": [], "lr": []
    }
    best_score = -1e9
    best_epoch = 1
    stopped_epoch = cfg.max_epochs
    best_state = copy.deepcopy(model.state_dict())
    ema_score: Optional[float] = None
    stagnant = 0
    t0 = time.time()

    train_loader: DataLoader = bundle["train_loader"]
    val_loader: DataLoader = bundle["val_loader"]
    test_loader: DataLoader = bundle["test_loader"]

    for epoch in range(1, cfg.max_epochs + 1):
        if epoch <= cfg.warmup_epochs:
            w_lr = cfg.learning_rate * (epoch / max(cfg.warmup_epochs, 1))
            for pg in optimizer.param_groups:
                pg["lr"] = w_lr

        cur_lr = float(optimizer.param_groups[0]["lr"])
        model.train()
        loss_sum, n_seen = 0.0, 0

        for bx, by in train_loader:
            bx = bx.to(target_device, non_blocking=True)
            by = by.to(target_device, non_blocking=True)
            if cfg.online_noise_std > 0:
                mask = (bx.abs().sum(dim=-1, keepdim=True) > 0).to(bx.dtype)
                bx = bx + torch.randn_like(bx) * cfg.online_noise_std * mask

            optimizer.zero_grad(set_to_none=True)
            if use_amp:
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=True):
                    logits = model(bx)
                    loss = criterion(logits, by)
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
            else:
                logits = model(bx)
                loss = criterion(logits, by)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            bs_n = by.size(0)
            loss_sum += loss.item() * bs_n
            n_seen += bs_n

        avg_loss = loss_sum / max(n_seen, 1)
        val_prob, val_true = predict_probs(model, val_loader, target_device)
        val_m = compute_binary_metrics(val_true, val_prob, 0.50)
        try:
            val_auc = float(roc_auc_score(val_true, val_prob))
        except ValueError:
            val_auc = 0.5

        sel = 0.55 * val_m["TSS"] + 0.20 * val_m["ACC"] + 0.25 * val_auc
        ema_score = sel if ema_score is None else (0.4 * sel + 0.6 * ema_score)

        history["train_loss"].append(avg_loss)
        history["val_acc"].append(val_m["ACC"])
        history["val_bacc"].append(val_m["BACC"])
        history["val_tss"].append(val_m["TSS"])
        history["val_auc"].append(val_auc)
        history["lr"].append(cur_lr)

        improved = (epoch == 1) or (sel > best_score + cfg.min_score_delta)
        if improved:
            best_score = sel
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stagnant = 0
        else:
            stagnant += 1

        if epoch > cfg.warmup_epochs:
            lr_prev = float(optimizer.param_groups[0]["lr"])
            scheduler.step(ema_score)
            lr_now = float(optimizer.param_groups[0]["lr"])
            if lr_now < lr_prev - 1e-12 and cfg.rollback_on_lr_decay:
                model.load_state_dict(best_state)
                if verbose:
                    print(f"  [LR Decay] Epoch {epoch:02d}: {lr_prev:.2e} -> {lr_now:.2e} (rollback Best Epoch {best_epoch})")

        if verbose and (epoch == 1 or epoch % 5 == 0 or improved):
            mark = " *BEST*" if improved else ""
            print(
                f"  Epoch {epoch:02d} | Loss: {avg_loss:.4f} | Val ACC: {val_m['ACC']*100:5.2f}% | "
                f"Val BACC: {val_m['BACC']*100:5.2f}% | Val TSS: {val_m['TSS']:.4f} | AUC: {val_auc:.4f}{mark}"
            )

        if epoch >= cfg.min_epochs and stagnant >= cfg.early_stop_patience:
            stopped_epoch = epoch
            if verbose:
                print(f"  -> Early stopping di epoch {epoch} (Best Epoch = {best_epoch}).")
            break

    elapsed = time.time() - t0
    model.load_state_dict(best_state)

    val_prob_raw, val_true = predict_probs(model, val_loader, target_device)
    test_prob_raw, test_true = predict_probs(model, test_loader, target_device)

    iso = fit_isotonic_calibrator(val_prob_raw, val_true)
    val_prob_cal = iso.predict(val_prob_raw.astype(np.float64))
    test_prob_cal = iso.predict(test_prob_raw.astype(np.float64))

    opt_thr = tune_threshold_on_validation(val_true, val_prob_cal)
    test_det_opt = compute_binary_metrics(test_true, test_prob_cal, opt_thr)
    test_det_05 = compute_binary_metrics(test_true, test_prob_cal, 0.50)

    result: Dict[str, object] = {
        "model": model,
        "calibrator": iso,
        "history": history,
        "elapsed_sec": elapsed,
        "best_epoch": best_epoch,
        "stopped_epoch": stopped_epoch,
        "class_weights": bundle["class_weights"],
        "optimal_threshold": opt_thr,
        "test_metrics": test_det_opt,
        "test_metrics_thr05": test_det_05,
        "prob_uncal": compute_brier_metrics(test_true, test_prob_raw),
        "prob_cal": compute_brier_metrics(test_true, test_prob_cal),
        "test_true": test_true,
        "test_prob_raw": test_prob_raw,
        "test_prob_cal": test_prob_cal,
    }

    if export_pt_path is not None:
        pt_dst = Path(export_pt_path)
        pt_dst.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), pt_dst)
        result["pt_path"] = str(pt_dst)

    if export_joblib_path is not None:
        saved_jb = export_solarflarenet_joblib(result, bundle, cfg, export_joblib_path)
        result["joblib_path"] = str(saved_jb)

    return result


# =============================================================================
# 2. Orchestrator Eksperimen Utama, RQ1 (Bobot), & RQ2/RQ3 (Transformasi) NB03
# =============================================================================


def run_main_class_weighted_experiments(
    raw_root: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    scaling_method: str = "signed_log_minmax",
    num_workers: int = 0,
    seed: int = 42,
    export_joblib: bool = True,
    export_pt: bool = True,
    verbose: bool = True,
) -> Dict[str, object]:
    """Menjalankan pelatihan utama NB03 (Sel 18) untuk >=C, >=M, >=M5, menyimpan CSV & ekspor .joblib."""
    device = configure_compute_device()
    base_cfg = ImbalanceModelConfig(scaling_method=scaling_method, seed=seed)
    data_root = Path(raw_root) if raw_root is not None else base_cfg.raw_data_root
    out_dir = Path(output_dir) if output_dir is not None else base_cfg.results_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    prepare_njit_lstmpredict_dataset(data_root)
    raw_cache = {cat: read_njit_splits(cat, raw_root=data_root) for cat in FLARE_CATEGORIES}

    weighted_results: Dict[str, Dict[str, object]] = {}
    main_table_rows, prob_table_rows, joblib_paths = [], [], {}

    for cat in FLARE_CATEGORIES:
        cfg = ImbalanceModelConfig(
            project_root=base_cfg.project_root,
            flare_category=cat,
            feature_mode="njit_top_k",
            scaling_method=scaling_method,
            append_temporal_deltas=True,
            class_weight_scheme="power_balanced",
            power_weight_alpha=0.65,
            loss_type="weighted_focal",
            seed=seed,
            export_joblib=export_joblib,
        )
        bundle = prepare_imbalance_dataloaders(cfg, raw_splits=raw_cache[cat], num_workers=num_workers)
        jb_path = (out_dir / f"nb03_solarflarenet_weighted_{cat}.joblib") if export_joblib else None
        pt_path = (out_dir / f"nb03_solarflarenet_weighted_{cat}.pt") if export_pt else None

        res = train_class_weighted_solarflarenet(
            bundle,
            cfg,
            device=device,
            verbose=verbose,
            export_joblib_path=jb_path,
            export_pt_path=pt_path,
        )
        weighted_results[cat] = res
        if jb_path is not None:
            joblib_paths[cat] = str(jb_path)

        m = res["test_metrics"]
        p23 = PAPER_2023_TARGETS_24H[cat]
        l19 = LIU_2019_NJIT_TARGETS_24H[cat]
        w_pos = float(bundle["class_weights"][1])
        acc_att, _ = attainment_status(m["ACC"], p23["ACC"])
        bacc_att, _ = attainment_status(m["BACC"], p23["BACC"])
        tss_att_p23, _ = attainment_status(m["TSS"], p23["TSS"])
        tss_att_l19, _ = attainment_status(m["TSS"], l19["TSS"])

        main_table_rows.append({
            "Kelas": f">={cat}",
            "Bobot [w0, w1]": f"[1.00, {w_pos:.2f}]",
            "ACC (%)": round(m["ACC"] * 100, 2),
            "Target ACC Paper (%)": round(p23["ACC"] * 100, 2),
            "Capaian ACC (%)": round(acc_att, 2),
            "BACC (%)": round(m["BACC"] * 100, 2),
            "Capaian BACC (%)": round(bacc_att, 2),
            "Recall (%)": round(m["Recall"] * 100, 2),
            "Precision (%)": round(m["Precision"] * 100, 2),
            "TSS (Kita)": round(m["TSS"], 4),
            "TSS (Paper 2023)": p23["TSS"],
            "Capaian TSS vs 2023 (%)": round(tss_att_p23, 2),
            "TSS (Liu 2019 NJIT)": l19["TSS"],
            "Capaian TSS vs Liu2019 (%)": round(tss_att_l19, 2),
            "Best Epoch": res["best_epoch"],
            "Threshold": round(res["optimal_threshold"], 3),
        })

        prob_table_rows.append({
            "Kelas": f">={cat}",
            "BS (Sebelum Kalibrasi)": round(res["prob_uncal"]["BS"], 4),
            "BS (Sesudah Isotonic)": round(res["prob_cal"]["BS"], 4),
            "BS (Paper 2023)": PAPER_2023_PROB_TARGETS_24H[cat]["BS"],
            "BSS (Sebelum Kalibrasi)": round(res["prob_uncal"]["BSS"], 4),
            "BSS (Sesudah Isotonic)": round(res["prob_cal"]["BSS"], 4),
            "BSS (Paper 2023)": PAPER_2023_PROB_TARGETS_24H[cat]["BSS"],
        })

        del bundle
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    main_df = pd.DataFrame(main_table_rows)
    prob_df = pd.DataFrame(prob_table_rows)
    main_df.to_csv(out_dir / "nb03_tabel_3_hasil_utama_class_weighted.csv", index=False)
    prob_df.to_csv(out_dir / "nb03_tabel_4_probabilistik_isotonic.csv", index=False)

    return {
        "weighted_results": weighted_results,
        "main_results_df": main_df,
        "prob_results_df": prob_df,
        "joblib_paths": joblib_paths,
        "raw_splits_cache": raw_cache,
    }


def run_weighting_scheme_comparison(
    weighted_results: Optional[Dict[str, Dict[str, object]]] = None,
    raw_root: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    scaling_method: str = "signed_log_minmax",
    num_workers: int = 0,
    seed: int = 42,
    verbose: bool = False,
) -> pd.DataFrame:
    """Menjalankan studi perbandingan 4 konfigurasi bobot kelas NB03 (Sel 21 -> Tabel 5)."""
    device = configure_compute_device()
    base_cfg = ImbalanceModelConfig(scaling_method=scaling_method, seed=seed)
    data_root = Path(raw_root) if raw_root is not None else base_cfg.raw_data_root
    out_dir = Path(output_dir) if output_dir is not None else base_cfg.results_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    scheme_study_rows = []
    experiment_specs = [
        ("1. Tanpa Bobot (Unweighted CE)", "unweighted", "weighted_ce", False),
        ("2. Inverse-Balanced Weight (CE)", "inverse_balanced", "weighted_ce", False),
        ("3. Power-Balanced Weight (CE)", "power_balanced", "weighted_ce", False),
    ]

    for cat in FLARE_CATEGORIES:
        raw_split = read_njit_splits(cat, raw_root=data_root)
        for exp_label, w_scheme, l_type, use_gwn in experiment_specs:
            exp_cfg = ImbalanceModelConfig(
                project_root=base_cfg.project_root,
                flare_category=cat,
                feature_mode="njit_top_k",
                scaling_method=scaling_method,
                append_temporal_deltas=True,
                use_gwn_augmentation=use_gwn,
                class_weight_scheme=w_scheme,
                loss_type=l_type,
                max_epochs=80,
                early_stop_patience=10,
                lr_reduce_patience=4,
                seed=seed,
            )
            exp_bundle = prepare_imbalance_dataloaders(exp_cfg, raw_splits=raw_split, num_workers=num_workers)
            exp_res = train_class_weighted_solarflarenet(exp_bundle, exp_cfg, device=device, verbose=verbose)
            m = exp_res["test_metrics"]
            w1 = float(exp_bundle["class_weights"][1])
            scheme_study_rows.append({
                "Kelas": f">={cat}",
                "Konfigurasi Bobot": exp_label,
                "w_pos": round(w1, 2),
                "ACC (%)": round(m["ACC"] * 100, 2),
                "BACC (%)": round(m["BACC"] * 100, 2),
                "Recall (%)": round(m["Recall"] * 100, 2),
                "Precision (%)": round(m["Precision"] * 100, 2),
                "TSS": round(m["TSS"], 4),
                "BSS (Cal)": round(exp_res["prob_cal"]["BSS"], 4),
            })
            del exp_bundle, exp_res
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        if weighted_results is not None and cat in weighted_results:
            main_r = weighted_results[cat]
            mm = main_r["test_metrics"]
            scheme_study_rows.append({
                "Kelas": f">={cat}",
                "Konfigurasi Bobot": "4. Power-Balanced Focal + GWN (Utama)",
                "w_pos": round(float(main_r["class_weights"][1]), 2),
                "ACC (%)": round(mm["ACC"] * 100, 2),
                "BACC (%)": round(mm["BACC"] * 100, 2),
                "Recall (%)": round(mm["Recall"] * 100, 2),
                "Precision (%)": round(mm["Precision"] * 100, 2),
                "TSS": round(mm["TSS"], 4),
                "BSS (Cal)": round(main_r["prob_cal"]["BSS"], 4),
            })

    df = pd.DataFrame(scheme_study_rows)
    df.to_csv(out_dir / "nb03_tabel_5_studi_perbandingan_bobot_imbalance.csv", index=False)
    return df


def run_nonlinear_transform_comparison(
    weighted_results: Optional[Dict[str, Dict[str, object]]] = None,
    raw_root: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    default_scaling_method: str = "signed_log_minmax",
    num_workers: int = 0,
    seed: int = 42,
    verbose: bool = False,
) -> pd.DataFrame:
    """Menjalankan studi perbandingan transformasi Min-Max vs Log1p vs Yeo-Johnson NB03 (Sel 23 -> Tabel 6)."""
    device = configure_compute_device()
    base_cfg = ImbalanceModelConfig(scaling_method=default_scaling_method, seed=seed)
    data_root = Path(raw_root) if raw_root is not None else base_cfg.raw_data_root
    out_dir = Path(output_dir) if output_dir is not None else base_cfg.results_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for cat in FLARE_CATEGORIES:
        raw_split = read_njit_splits(cat, raw_root=data_root)
        for label_t, t_method in TRANSFORM_CANDIDATES:
            if weighted_results is not None and t_method == default_scaling_method and cat in weighted_results:
                t_res = weighted_results[cat]
            else:
                t_cfg = ImbalanceModelConfig(
                    project_root=base_cfg.project_root,
                    flare_category=cat,
                    feature_mode="njit_top_k",
                    scaling_method=t_method,
                    append_temporal_deltas=True,
                    class_weight_scheme="power_balanced",
                    power_weight_alpha=0.65,
                    loss_type="weighted_focal",
                    max_epochs=120,
                    early_stop_patience=12,
                    lr_reduce_patience=4,
                    seed=seed,
                )
                t_bundle = prepare_imbalance_dataloaders(t_cfg, raw_splits=raw_split, num_workers=num_workers)
                t_res = train_class_weighted_solarflarenet(t_bundle, t_cfg, device=device, verbose=verbose)
                del t_bundle
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            tm = t_res["test_metrics"]
            rows.append({
                "Kelas": f">={cat}",
                "Metode Transformasi": label_t,
                "ACC (%)": round(tm["ACC"] * 100.0, 2),
                "BACC (%)": round(tm["BACC"] * 100.0, 2),
                "Recall (%)": round(tm["Recall"] * 100.0, 2),
                "Precision (%)": round(tm["Precision"] * 100.0, 2),
                "TSS": round(tm["TSS"], 4),
                "BS (Cal)": round(t_res["prob_cal"]["BS"], 4),
                "BSS (Cal)": round(t_res["prob_cal"]["BSS"], 4),
                "Best Epoch": t_res["best_epoch"],
            })

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "nb03_tabel_6_eksperimen_transformasi_nonlinear.csv", index=False)
    return df


# =============================================================================
# 3. Fungsi Legacy Tahap Pendahuluan (Kompatibilitas Arsip Notebook 01)
# =============================================================================


def train_and_evaluate(
    model: nn.Module,
    data_bundle: Dict[str, object],
    cfg: ExperimentConfig,
    device: Optional[torch.device] = None,
    tune_threshold: bool = False,
    verbose: bool = True,
    export_joblib_path: Optional[Union[str, Path]] = None,
) -> Dict[str, object]:
    """Training loop tahap pendahuluan (arsip Notebook 01) + dukungan opsional ekspor `.joblib`."""
    set_seed(cfg.seed)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = model.to(device)
    train_loader: DataLoader = data_bundle["train_loader"]
    val_loader: DataLoader = data_bundle["val_loader"]
    test_loader: DataLoader = data_bundle["test_loader"]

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
        criterion: nn.Module = FocalLoss(
            alpha=class_weights if cfg.use_class_weights else None,
            gamma=cfg.focal_gamma,
        )
    else:
        criterion = nn.CrossEntropyLoss(weight=class_weights if cfg.use_class_weights else None)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs, eta_min=1e-5)
        if cfg.use_cosine_scheduler
        else torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)
    )

    use_amp = device.type == "cuda"
    use_bf16 = use_amp and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = None
    if use_amp and not use_bf16:
        scaler = (
            torch.amp.GradScaler("cuda", enabled=True)
            if hasattr(torch.amp, "GradScaler")
            else torch.cuda.amp.GradScaler(enabled=True)
        )

    history: Dict[str, List[float]] = {"train_loss": [], "val_tss": [], "val_bacc": [], "val_bs": []}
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
                f"  Epoch {epoch:02d}/{cfg.epochs:02d} | Loss: {avg_loss:.4f} | "
                f"Val TSS: {val_det['TSS']:.4f} | Val BACC: {val_det['BACC']:.4f} | Val BS: {val_prob_m['BS']:.4f}"
            )

        if no_improve >= cfg.patience:
            if verbose:
                print(f"  Early stopping pada epoch {epoch} (best Val TSS = {best_val_tss:.4f})")
            break

    elapsed = time.time() - start_time
    model.load_state_dict(best_state)

    val_prob, val_true = predict_probabilities(model, val_loader, device)
    test_prob, test_true = predict_probabilities(model, test_loader, device)
    test_prob_cal, iso_model = calibrate_probabilities_isotonic(val_prob, val_true, test_prob)

    threshold = 0.5
    if tune_threshold:
        threshold, _ = find_optimal_tss_threshold(val_true, val_prob)

    test_det = compute_deterministic_metrics(test_true, test_prob, threshold=threshold)
    test_prob_uncal = compute_probabilistic_metrics(test_true, test_prob)
    test_prob_cal_m = compute_probabilistic_metrics(test_true, test_prob_cal)

    out: Dict[str, object] = {
        "model": model,
        "isotonic_calibrator": iso_model,
        "history": history,
        "elapsed_sec": elapsed,
        "best_val_tss": best_val_tss,
        "test_deterministic": test_det,
        "test_prob_uncalibrated": test_prob_uncal,
        "test_prob_calibrated": test_prob_cal_m,
        "test_y_true": test_true,
        "test_y_prob": test_prob,
        "test_y_prob_cal": test_prob_cal,
    }

    if export_joblib_path is not None:
        saved_jb = export_solarflarenet_joblib(out, data_bundle, cfg, export_joblib_path)
        out["joblib_path"] = str(saved_jb)

    return out
