"""Unit tests for inference, feature preparation, calibration, and risk tiers."""
import numpy as np
import pandas as pd
import pytest

from src.models.features import ENGINEERED_FEATURE_NAMES, get_raw_feature_names, prepare_features_df
from src.models.inference import apply_platt_calibration, get_risk_tier, load_artifacts, predict


@pytest.fixture(scope="module")
def artifacts():
    art = load_artifacts("results/models")
    assert art is not None, "Model artifacts must be present in results/models/"
    return art


def test_artifacts_loading(artifacts):
    """Verifies all required models and metadata are successfully loaded."""
    for key in ["cnn", "lstm", "transformer", "xgb_base", "meta", "scaler", "feature_names"]:
        assert key in artifacts
        assert artifacts[key] is not None
    assert len(artifacts["feature_names"]) >= 30


def test_predict_pipeline(artifacts):
    """Verifies inference generates bounded probabilities from raw 30-column input."""
    raw_cols = get_raw_feature_names(artifacts["feature_names"])
    data = {f: np.abs(np.random.randn(5)).tolist() if f in ("Time", "Amount") else np.random.randn(5).tolist() for f in raw_cols}
    df = pd.DataFrame(data)

    preds = predict(artifacts, df)

    expected_cols = ["1D-CNN", "Bi-LSTM", "Transformer", "XGBoost (Raw)", "Ensemble"]
    for col in expected_cols:
        assert col in preds.columns
        assert (preds[col] >= 0.0).all()
        assert (preds[col] <= 1.0).all()

    assert len(preds) == 5


def test_prepare_features_auto_engineering_and_validation():
    """Verifies auto-computation of engineered features and NaN/missing rejection."""
    raw_cols = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
    expected_33 = raw_cols + list(ENGINEERED_FEATURE_NAMES)

    df_raw = pd.DataFrame([{c: 10.0 if c in ("Time", "Amount") else 0.1 for c in raw_cols}])
    prepared = prepare_features_df(df_raw, expected_33)
    assert list(prepared.columns) == expected_33
    assert prepared["Amount_log"].iloc[0] == pytest.approx(np.log1p(10.0), rel=1e-5)

    # Missing raw column should raise ValueError
    with pytest.raises(ValueError, match="Missing required model features"):
        prepare_features_df(df_raw.drop(columns=["V14"]), expected_33)

    # NaN value should raise ValueError
    df_nan = df_raw.copy()
    df_nan.loc[0, "V1"] = np.nan
    with pytest.raises(ValueError, match="NaN or infinite"):
        prepare_features_df(df_nan, expected_33)


def test_platt_calibration_bounds():
    """Verifies Platt calibration maps probabilities monotonically within [0, 1]."""
    raw = np.array([0.0, 0.25, 0.5, 0.85, 1.0], dtype="float32")
    cal = apply_platt_calibration(raw, coef=1.5, intercept=-2.0)
    assert cal.shape == raw.shape
    assert np.all((cal >= 0.0) & (cal <= 1.0))
    assert np.all(np.diff(cal) > 0)


def test_risk_tier_classification():
    """Verifies risk tier categorization thresholds."""
    label_crit, badge_crit, _ = get_risk_tier(0.92, threshold=0.50)
    assert "CRITICAL" in label_crit
    assert badge_crit == "badge-danger"

    label_high, badge_high, _ = get_risk_tier(0.55, threshold=0.50)
    assert "HIGH RISK" in label_high
    assert badge_high == "badge-warning"

    label_mon, badge_mon, _ = get_risk_tier(0.35, threshold=0.50)
    assert "MONITOR" in label_mon
    assert badge_mon == "badge-info"

    label_clean, badge_clean, _ = get_risk_tier(0.05, threshold=0.50)
    assert "CLEAN" in label_clean
    assert badge_clean == "badge-online"
