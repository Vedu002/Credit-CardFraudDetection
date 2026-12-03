"""Explainable AI (XAI) service using SHAP (SHapley Additive exPlanations)."""
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
import shap

from src.models.features import ENGINEERED_FEATURE_NAMES, engineer_features, prepare_features_df

BASE_LEARNER_NAMES = ["1D-CNN", "Bi-LSTM", "Transformer", "XGBoost (Raw)"]


def init_explainer(xgb_model: Any) -> shap.TreeExplainer:
    """Initializes high-performance TreeExplainer on an XGBoost model."""
    return shap.TreeExplainer(xgb_model)


def init_explainers(art: Dict[str, Any]) -> Dict[str, shap.TreeExplainer]:
    """Initializes SHAP TreeExplainers for both the raw XGBoost base and Stacking Meta-Learner."""
    return {
        "base": shap.TreeExplainer(art["xgb_base"]),
        "meta": shap.TreeExplainer(art["meta"]),
    }


def get_meta_shap_explanation(
    meta_explainer: shap.TreeExplainer,
    base_probs: Dict[str, float],
) -> List[Dict[str, Any]]:
    """Computes exact SHAP attributions of each base learner to the final Ensemble score."""
    vec = np.array([[
        float(base_probs["1D-CNN"]),
        float(base_probs["Bi-LSTM"]),
        float(base_probs["Transformer"]),
        float(base_probs["XGBoost (Raw)"]),
    ]], dtype="float32")
    explanation = meta_explainer(vec)
    vals = explanation[0].values
    contributions = []
    for idx, name in enumerate(BASE_LEARNER_NAMES):
        contributions.append({
            "model": name,
            "probability": float(vec[0, idx]),
            "shap_impact": float(vals[idx]),
        })
    contributions.sort(key=lambda item: abs(item["shap_impact"]), reverse=True)
    return contributions


def get_shap_explanation_object(
    explainer: shap.TreeExplainer,
    scaler: Any,
    row_dict: Dict[str, float],
    feature_names: List[str]
) -> shap.Explanation:
    """Computes SHAP Explanation for a single transaction, displaying unscaled readable values."""
    row_df = prepare_features_df(pd.DataFrame([row_dict]), feature_names)
    X_scaled = scaler.transform(row_df.values).astype("float32")
    X_scaled_df = pd.DataFrame(X_scaled, columns=feature_names)

    explanation = explainer(X_scaled_df)[0]
    # Replace standardized z-scores with actual raw/engineered feature values for readable plots
    return shap.Explanation(
        values=explanation.values,
        base_values=explanation.base_values,
        data=row_df.iloc[0].values,
        feature_names=feature_names,
    )


def get_shap_explanation(
    explainer: shap.TreeExplainer,
    scaler: Any,
    row_dict: Dict[str, float],
    feature_names: List[str]
) -> Tuple[np.ndarray, float]:
    """Computes exact SHAP values for a single transaction on the raw/engineered feature space.

    Returns:
        Tuple of (shap_values_array, base_value)
    """
    exp = get_shap_explanation_object(explainer, scaler, row_dict, feature_names)
    return np.asarray(exp.values), float(exp.base_values)


def _enrich_raw_row(raw_row: Dict[str, float], feature_names: List[str]) -> Dict[str, float]:
    if any(f in feature_names and f not in raw_row for f in ENGINEERED_FEATURE_NAMES):
        return engineer_features(pd.DataFrame([raw_row])).iloc[0].to_dict()
    return raw_row


def get_feature_shap_df(
    shap_vals: np.ndarray,
    feature_names: List[str],
    raw_row: Dict[str, float],
    top_k: int = 10,
) -> pd.DataFrame:
    """Returns a DataFrame of the top-k features by |SHAP| impact for plotting."""
    enriched_row = _enrich_raw_row(raw_row, feature_names)
    rows = []
    for idx, f_name in enumerate(feature_names):
        val = float(shap_vals[idx])
        rows.append({
            "Feature": f_name,
            "SHAP Impact": val,
            "Abs Impact": abs(val),
            "Feature Value": float(enriched_row.get(f_name, 0.0)),
            "Direction": "Fraud Risk (+)" if val >= 0 else "Clearance (-)",
        })
    df = pd.DataFrame(rows).sort_values("Abs Impact", ascending=False).head(top_k)
    return df.reset_index(drop=True)


def get_batch_mean_shap_df(
    explainer: shap.TreeExplainer,
    scaler: Any,
    df_input: pd.DataFrame,
    feature_names: List[str],
    top_k: int = 12,
    max_rows: int = 500,
) -> pd.DataFrame:
    """Computes global mean |SHAP| feature importance across a batch payload."""
    X_df = prepare_features_df(df_input, feature_names)
    if len(X_df) > max_rows:
        X_df = X_df.sample(n=max_rows, random_state=42)
    X_scaled = scaler.transform(X_df.values).astype("float32")
    X_scaled_df = pd.DataFrame(X_scaled, columns=feature_names)

    shap_values = explainer.shap_values(X_scaled_df)
    mean_abs = np.abs(shap_values).mean(axis=0)
    return (
        pd.DataFrame({
            "Feature": feature_names,
            "Mean |SHAP|": mean_abs.astype(float),
        })
        .sort_values("Mean |SHAP|", ascending=False)
        .head(top_k)
        .reset_index(drop=True)
    )


def get_top_drivers(
    shap_vals: np.ndarray,
    feature_names: List[str],
    raw_row: Dict[str, float],
    top_k: int = 3
) -> Dict[str, List[Dict[str, Any]]]:
    """Identifies the strongest features driving fraud risk or mitigating it.

    Returns:
        Dict with 'risk_drivers' and 'mitigating_factors'.
    """
    enriched_row = _enrich_raw_row(raw_row, feature_names)
    feat_names = np.array(feature_names)
    sorted_risk_idx = np.argsort(shap_vals)[::-1]
    sorted_mit_idx = np.argsort(shap_vals)

    risk_drivers = []
    for idx in sorted_risk_idx:
        val = float(shap_vals[idx])
        if val > 0.001 and len(risk_drivers) < top_k:
            f_name = feat_names[idx]
            risk_drivers.append({
                "feature": f_name,
                "raw_value": float(enriched_row.get(f_name, 0.0)),
                "shap_impact": val,
            })

    mitigating_factors = []
    for idx in sorted_mit_idx:
        val = float(shap_vals[idx])
        if val < -0.001 and len(mitigating_factors) < top_k:
            f_name = feat_names[idx]
            mitigating_factors.append({
                "feature": f_name,
                "raw_value": float(enriched_row.get(f_name, 0.0)),
                "shap_impact": val,
            })

    return {
        "risk_drivers": risk_drivers,
        "mitigating_factors": mitigating_factors,
    }
