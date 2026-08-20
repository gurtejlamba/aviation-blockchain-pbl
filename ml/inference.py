"""
predict_rul(sensor_window) -> dict

Inference endpoint for the Node.js backend bridge.
Accepts raw (unnormalised) sensor readings; returns a JSON-serialisable dict.

Node.js integration pattern (child_process.spawn):
    python3 -m ml.inference  <input piped as JSON on stdin>
                             <output JSON on stdout>

Example stdin:
    {"sensor_window": [[...18 values...], ..., [...18 values...]]}  # (30, 18)
Example stdout:
    {"predicted_rul": 37, "failure_risk": 0.70, "confidence": 0.88, "model": "GRU", "timestamp": "..."}
"""
from __future__ import annotations

import json
import pickle
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

from .config import FEATURE_COLS, MODELS_DIR, WINDOW_SIZE
from .gru_model import GRUNet

_MODEL_PATH = MODELS_DIR / "gru_rul_model.pt"
_SCALER_PATH = MODELS_DIR / "scaler.pkl"
_N_MC = 30           # Monte-Carlo dropout passes for uncertainty estimate
_CACHED_MODEL: GRUNet | None = None
_CACHED_SCALER: StandardScaler | None = None


def _load() -> tuple[GRUNet, StandardScaler]:
    global _CACHED_MODEL, _CACHED_SCALER
    if _CACHED_MODEL is None:
        model = GRUNet(n_features=len(FEATURE_COLS))
        model.load_state_dict(torch.load(_MODEL_PATH, map_location="cpu", weights_only=True))
        model.eval()
        _CACHED_MODEL = model
    if _CACHED_SCALER is None:
        with open(_SCALER_PATH, "rb") as f:
            _CACHED_SCALER = pickle.load(f)
    return _CACHED_MODEL, _CACHED_SCALER


def _mc_predict(model: GRUNet, x: torch.Tensor) -> tuple[float, float]:
    """
    Run _N_MC stochastic forward passes with dropout active.
    Returns (mean_pred, std_pred); std is the epistemic uncertainty proxy.
    """
    model.train()  # keeps Dropout layers stochastic
    with torch.no_grad():
        draws = torch.stack([model(x) for _ in range(_N_MC)])
    model.eval()
    return float(draws.mean()), float(draws.std())


def predict_rul(sensor_window: list | np.ndarray) -> dict:
    """
    Predict RUL for one engine given a recent sensor window.

    Args:
        sensor_window: array-like, shape (WINDOW_SIZE, len(FEATURE_COLS)) = (30, 18).
            A single row of shape (18,) is accepted and tiled to (30, 18).
            Column order must match FEATURE_COLS:
                [op1, op2, op3, sensor_2, sensor_3, sensor_4, sensor_6,
                 sensor_7, sensor_8, sensor_9, sensor_11, sensor_12,
                 sensor_13, sensor_14, sensor_15, sensor_17, sensor_20, sensor_21]
            Raw (unnormalised) values expected.

    Returns:
        {
            "predicted_rul":  int,    # cycles remaining, clipped to [0, 125]
            "failure_risk":   float,  # 0.0 (healthy) → 1.0 (imminent failure)
            "confidence":     float,  # 0.0 (uncertain) → 1.0 (very certain)
            "model":          "GRU",
            "timestamp":      str     # ISO-8601 UTC
        }
    """
    window = np.array(sensor_window, dtype=np.float32)

    if window.ndim == 1:
        window = np.tile(window, (WINDOW_SIZE, 1))

    if window.shape != (WINDOW_SIZE, len(FEATURE_COLS)):
        raise ValueError(
            f"sensor_window must be shape ({WINDOW_SIZE}, {len(FEATURE_COLS)}), "
            f"got {window.shape}.  "
            f"Column order: {FEATURE_COLS}"
        )

    model, scaler = _load()
    # Apply the global training scaler — same transform used during training
    norm = scaler.transform(window).astype(np.float32)

    x = torch.from_numpy(norm[np.newaxis])   # (1, 30, 18)

    mean_pred, std_pred = _mc_predict(model, x)  # model already loaded above
    rul = int(np.clip(round(mean_pred), 0, 125))

    # failure_risk: linear 0→1 as RUL goes 125→0
    failure_risk = round(float(1.0 - rul / 125.0), 4)

    # confidence: std < 5 cycles is tight; > 20 cycles is very uncertain
    confidence = round(float(max(0.0, min(1.0, 1.0 - std_pred / 20.0))), 4)

    return {
        "predicted_rul": rul,
        "failure_risk": failure_risk,
        "confidence": confidence,
        "model": "GRU",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


if __name__ == "__main__":
    # CLI entry point for Node.js bridge: read JSON from stdin, write to stdout
    payload = json.loads(sys.stdin.read())
    result = predict_rul(payload["sensor_window"])
    print(json.dumps(result))
