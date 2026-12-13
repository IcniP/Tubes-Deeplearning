"""Utilitas ekspor, pemuatan, dan inferensi artefak model SolarFlareNet dalam format `.joblib`.

PIC Modul: Muhammad Bimastiar (123140211)
Membungkus bobot CPU model PyTorch (state_dict), parameter arsitektur, preprocessor non-linear,
kalibrator IsotonicRegression, dan ambang keputusan optimal dalam satu berkas `.joblib` portabel.
"""

from dataclasses import is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional, Union

import joblib
import numpy as np
import pandas as pd
import torch

from .dataset import build_temporal_sequences, transform_dataframe_with_preprocessor
from .models import SolarFlareNet


def _serialize_config(cfg: object) -> Dict[str, object]:
    """Mengubah objek config menjadi dict primitif tanpa dependensi tipe Path spesifik OS."""
    if cfg is None:
        return {}
    if hasattr(cfg, "to_serializable_dict"):
        return cfg.to_serializable_dict()
    if is_dataclass(cfg):
        out: Dict[str, object] = {}
        for k, v in cfg.__dict__.items():
            out[k] = str(v) if isinstance(v, Path) else v
        return out
    if isinstance(cfg, dict):
        return {k: (str(v) if isinstance(v, Path) else v) for k, v in cfg.items()}
    return {"repr": repr(cfg)}


def export_solarflarenet_joblib(
    result: Dict[str, object],
    bundle: Optional[Dict[str, object]],
    cfg: object,
    output_path: Union[str, Path],
    compress: int = 3,
) -> Path:
    """
    Mengekspor model SolarFlareNet yang telah dilatih beserta pipeline prapemrosesan & kalibrasinya
    ke dalam satu berkas `.joblib` portabel (bobot selalu dipindahkan ke CPU).
    """
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    model = result["model"]
    cpu_state_dict = {k: v.detach().cpu() for k, v in model.state_dict().items()}

    if bundle is not None and "input_dim" in bundle:
        input_dim = int(bundle["input_dim"])
    elif "input_bn.bn.weight" in cpu_state_dict:
        input_dim = int(cpu_state_dict["input_bn.bn.weight"].shape[0])
    else:
        input_dim = int(getattr(model, "input_dim", 9))

    model_kwargs = {
        "input_dim": input_dim,
        "embed_dim": int(getattr(model, "embed_dim", getattr(cfg, "embedding_dim", getattr(cfg, "d_model", 32)))),
        "num_heads": int(getattr(model, "num_heads", getattr(cfg, "attention_heads", getattr(cfg, "num_heads", 4)))),
        "num_blocks": int(getattr(model, "num_blocks", getattr(cfg, "encoder_blocks", getattr(cfg, "num_tebs", 4)))),
        "dropout": float(getattr(model, "dropout", getattr(cfg, "dropout_rate", getattr(cfg, "dropout", 0.25)))),
        "use_conv": bool(getattr(model, "use_conv", True)),
        "use_lstm": bool(getattr(model, "use_lstm", True)),
        "pooling_mode": str(getattr(model, "pooling_mode", "concat_last_mean")),
        "residual_lstm": bool(getattr(model, "residual_lstm", True)),
        "activation": str(getattr(model, "activation", "gelu")),
    }

    cw = result.get("class_weights")
    cw_list = cw.tolist() if hasattr(cw, "tolist") else cw

    artifact: Dict[str, object] = {
        "format_version": "1.0",
        "framework": "pytorch+sklearn",
        "model_name": "SolarFlareNet",
        "flare_category": getattr(cfg, "flare_category", getattr(cfg, "flare_class", "unknown")),
        "model_kwargs": model_kwargs,
        "model_state_dict": cpu_state_dict,
        "config": _serialize_config(cfg),
        "base_features": list(bundle.get("base_features", [])) if bundle is not None else [],
        "input_dim": input_dim,
        "append_temporal_deltas": bool(getattr(cfg, "append_temporal_deltas", False)),
        "window_length": int(getattr(cfg, "window_length", getattr(cfg, "seq_len", 10))),
        "max_gap_hours": float(getattr(cfg, "max_gap_hours", 1.5)),
        "preprocessor": bundle.get("preprocessor") if bundle is not None else None,
        "calibrator": result.get("calibrator") or result.get("isotonic_calibrator"),
        "optimal_threshold": float(result.get("optimal_threshold", 0.5)),
        "class_weights": cw_list,
        "best_epoch": result.get("best_epoch"),
        "stopped_epoch": result.get("stopped_epoch"),
        "test_metrics": result.get("test_metrics") or result.get("test_deterministic"),
        "prob_uncal": result.get("prob_uncal") or result.get("test_prob_uncalibrated"),
        "prob_cal": result.get("prob_cal") or result.get("test_prob_calibrated"),
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    joblib.dump(artifact, out_path, compress=compress)
    return out_path


def load_solarflarenet_joblib(
    joblib_path: Union[str, Path],
    device: Optional[torch.device] = None,
) -> Dict[str, object]:
    """Memuat kembali berkas `.joblib` dan merekonstruksi model SolarFlareNet siap inferensi."""
    artifact = joblib.load(Path(joblib_path))
    target_device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = SolarFlareNet(**artifact["model_kwargs"])
    model.load_state_dict(artifact["model_state_dict"])
    model = model.to(target_device)
    model.eval()

    loaded = dict(artifact)
    loaded["model"] = model
    loaded["device"] = target_device
    return loaded


@torch.no_grad()
def predict_with_joblib_artifact(
    loaded_artifact: Dict[str, object],
    inputs: Union[np.ndarray, pd.DataFrame],
    batch_size: int = 512,
    device: Optional[torch.device] = None,
) -> Dict[str, object]:
    """
    Menjalankan inferensi end-to-end menggunakan artefak `.joblib` yang telah dimuat:
    - Jika `inputs` berupa DataFrame mentah, otomatis menjalankan `preprocessor` & sekuens m=10.
    - Jika `inputs` berupa tensor sekuens NumPy `(N, L, F)` atau `(L, F)`, langsung memprediksi.
    Mengembalikan dict: `prob_raw`, `prob_calibrated`, `pred_label`, dan `threshold`.
    """
    model: SolarFlareNet = loaded_artifact["model"]
    target_device = device if device is not None else loaded_artifact.get("device", torch.device("cpu"))
    model = model.to(target_device)
    model.eval()

    if isinstance(inputs, pd.DataFrame):
        preprocessor = loaded_artifact.get("preprocessor")
        if preprocessor is None:
            raise ValueError("Artefak joblib tidak menyimpan preprocessor untuk mengolah DataFrame mentah.")
        scaled_df = transform_dataframe_with_preprocessor(inputs, preprocessor)
        seq_arr, _, _ = build_temporal_sequences(
            scaled_df,
            feature_columns=list(loaded_artifact["base_features"]),
            window_length=int(loaded_artifact.get("window_length", 10)),
            append_temporal_deltas=bool(loaded_artifact.get("append_temporal_deltas", True)),
            max_gap_hours=float(loaded_artifact.get("max_gap_hours", 1.5)),
        )
    else:
        seq_arr = np.asarray(inputs, dtype=np.float32)
        if seq_arr.ndim == 2:
            seq_arr = seq_arr[None, :, :]
        if seq_arr.ndim != 3:
            raise ValueError(f"Input ndarray harus berdimensi (N, L, F) atau (L, F), diterima {seq_arr.shape}.")

    prob_chunks = []
    n_rows = len(seq_arr)
    for start in range(0, n_rows, batch_size):
        batch_t = torch.from_numpy(seq_arr[start : start + batch_size]).float().to(target_device)
        logits = model(batch_t)
        probs = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy()
        prob_chunks.append(probs)

    prob_raw = np.concatenate(prob_chunks, axis=0) if prob_chunks else np.array([], dtype=np.float64)
    calibrator = loaded_artifact.get("calibrator")
    if calibrator is not None and len(prob_raw) > 0:
        prob_cal = np.clip(calibrator.predict(prob_raw.astype(np.float64)), 0.0, 1.0)
    else:
        prob_cal = prob_raw.astype(np.float64)

    thr = float(loaded_artifact.get("optimal_threshold", 0.5))
    pred_label = (prob_cal >= thr).astype(np.int64)

    return {
        "prob_raw": prob_raw,
        "prob_calibrated": prob_cal,
        "pred_label": pred_label,
        "threshold": thr,
    }
