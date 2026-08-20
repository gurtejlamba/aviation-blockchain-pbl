"""
ml — predictive-maintenance module for Aviation PBL-2 (Hyperledger Fabric project).

Public API (used by the Node.js backend bridge):
    from ml.inference import predict_rul
    result = predict_rul(sensor_window)   # returns JSON-serialisable dict

Train all models:
    python -m ml.train   (from repo root)
"""
from .inference import predict_rul

__all__ = ["predict_rul"]
