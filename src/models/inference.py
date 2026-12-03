"""Inference service for hybrid neural-stacking fraud detection ensemble."""
import json
import os
from typing import Any, Dict, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from xgboost import XGBClassifier

from src.models.custom_layers import PositionEmbedding
from src.models.features import prepare_features_df


def load_artifacts(models_dir: str = "results/models") -> Optional[Dict[str, Any]]:
    """Loads all model weights, scalers, optional calibrators, and metadata from disk.

    Args:
        models_dir: Path to directory containing saved artifacts.

    Returns:
        Dictionary of loaded artifacts or None if required artifacts are missing.
    """
    required_files = [
        "cnn.keras",
        "lstm.keras",
        "transformer.keras",
        "xgb_base.json",
        "meta_xgb.json",
        "scaler.pkl",
        "feature_names.json",
    ]
    missing = [f for f in required_files if not os.path.exists(os.path.join(models_dir, f))]
    if missing:
        return None

    custom_objects = {
        "PositionEmbedding": PositionEmbedding,
    }

    cnn = tf.keras.models.load_model(
        os.path.join(models_dir, "cnn.keras"), custom_objects=custom_objects
    )
    lstm = tf.keras.models.load_model(
        os.path.join(models_dir, "lstm.keras"), custom_objects=custom_objects
    )
    transformer = tf.keras.models.load_model(
        os.path.join(models_dir, "transformer.keras"), custom_objects=custom_objects
    )

    xgb_base = XGBClassifier()
    xgb_base.load_model(os.path.join(models_dir, "xgb_base.json"))

    meta = XGBClassifier()
    meta.load_model(os.path.join(models_dir, "meta_xgb.json"))

    scaler = joblib.load(os.path.join(models_dir, "scaler.pkl"))

    with open(os.path.join(models_dir, "feature_names.json"), "r") as f:
        feature_names = json.load(f)

    calibrators = None
    cal_path = os.path.join(models_dir, "calibrators.json")
    if os.path.exists(cal_path):
        with open(cal_path, "r") as f:
            calibrators = json.load(f)

    return {
        "cnn": cnn,
        "lstm": lstm,
        "transformer": transformer,
        "xgb_base": xgb_base,
        "meta": meta,
        "scaler": scaler,
        "feature_names": feature_names,
        "calibrators": calibrators,
    }


def _keras_infer(model: tf.keras.Model, X: np.ndarray, chunk_size: int = 4096) -> np.ndarray:
    """Fast direct forward pass avoiding tf.data.Dataset construction overhead."""
    n = len(X)
    if n <= chunk_size:
        return model(X, training=False).numpy().ravel()
    preds = [
        model(X[i:i + chunk_size], training=False).numpy().ravel()
        for i in range(0, n, chunk_size)
    ]
    return np.concatenate(preds, axis=0)


def apply_platt_calibration(probs: np.ndarray, coef: float, intercept: float) -> np.ndarray:
    """Applies temperature/Platt scaling in log-odds space."""
    clipped = np.clip(np.asarray(probs, dtype="float64"), 1e-6, 1.0 - 1e-6)
    logits = np.log(clipped / (1.0 - clipped))
    z = np.clip(coef * logits + intercept, -30.0, 30.0)
    return (1.0 / (1.0 + np.exp(-z))).astype("float32")


def predict_base_probabilities(art: Dict[str, Any], X_scaled: np.ndarray) -> Dict[str, np.ndarray]:
    """Computes base-learner probabilities (and calibrates if calibrators exist)."""
    raw_probs = {
        "1D-CNN": _keras_infer(art["cnn"], X_scaled),
        "Bi-LSTM": _keras_infer(art["lstm"], X_scaled),
        "Transformer": _keras_infer(art["transformer"], X_scaled),
        "XGBoost (Raw)": art["xgb_base"].predict_proba(X_scaled)[:, 1],
    }

    calibrators = art.get("calibrators")
    if calibrators:
        for name, params in calibrators.items():
            if name in raw_probs:
                raw_probs[name] = apply_platt_calibration(
                    raw_probs[name], params["coef"], params["intercept"]
                )
    return raw_probs


def predict(art: Dict[str, Any], df_input: pd.DataFrame) -> pd.DataFrame:
    """Executes validation, feature preparation, and inference across the full ensemble.

    Args:
        art: Artifact dictionary returned by load_artifacts.
        df_input: DataFrame containing raw or engineered features.

    Returns:
        pd.DataFrame with individual probabilities and the ensemble verdict.
    """
    feature_names = art["feature_names"]
    X_df = prepare_features_df(df_input, feature_names)
    X_scaled = art["scaler"].transform(X_df.values).astype("float32")

    base_probs = predict_base_probabilities(art, X_scaled)
    Z = np.column_stack([
        base_probs["1D-CNN"],
        base_probs["Bi-LSTM"],
        base_probs["Transformer"],
        base_probs["XGBoost (Raw)"],
    ])
    p_ensemble = art["meta"].predict_proba(Z)[:, 1]

    return pd.DataFrame({
        "1D-CNN": base_probs["1D-CNN"],
        "Bi-LSTM": base_probs["Bi-LSTM"],
        "Transformer": base_probs["Transformer"],
        "XGBoost (Raw)": base_probs["XGBoost (Raw)"],
        "Ensemble": p_ensemble,
    })


def get_risk_tier(prob: float, threshold: float = 0.5) -> Tuple[str, str, str]:
    """Computes unified risk tier classification and styling metadata.

    Returns:
        Tuple of (tier_label, badge_class, color_hex)
    """
    critical_cutoff = max(0.85, threshold)
    monitor_cutoff = min(0.30, max(0.15, threshold * 0.5))

    if prob >= critical_cutoff:
        return "🚨 CRITICAL", "badge-danger", "#EF4444"
    if prob >= threshold:
        return "⚠️ HIGH RISK", "badge-warning", "#F59E0B"
    if prob >= monitor_cutoff:
        return "🔍 MONITOR", "badge-info", "#3B82F6"
    return "✅ CLEAN", "badge-online", "#10B981"
