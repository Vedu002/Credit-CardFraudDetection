"""Unit tests for training pipeline, model architectures, and calibration."""
import numpy as np
import pandas as pd
import tensorflow as tf

from fraud_detection import (
    build_cnn,
    build_lstm,
    build_transformer,
    calibrate_base_predictions,
    evaluate,
    load_and_split,
)


def _make_synthetic_csv(path, n_rows=200):
    rng = np.random.default_rng(42)
    data = {f"V{i}": rng.normal(size=n_rows) for i in range(1, 29)}
    # Deliberately unsorted timestamps to test chronological sorting
    data["Time"] = rng.uniform(0, 172800, size=n_rows)
    data["Amount"] = rng.uniform(0, 500, size=n_rows)
    y = np.zeros(n_rows, dtype=int)
    y[:20] = 1
    rng.shuffle(y)
    data["Class"] = y
    pd.DataFrame(data).to_csv(path, index=False)


def test_load_and_split_time_vs_stratified(tmp_path):
    """Verifies chronological splitting prevents temporal leakage and engineering adds 3 columns."""
    csv_path = tmp_path / "synth.csv"
    _make_synthetic_csv(csv_path, n_rows=200)

    X_tr, y_tr, X_val, y_val, X_te, y_te, scaler, feat_names = load_and_split(
        str(csv_path), seed=42, split_mode="time", engineer=True
    )
    assert len(feat_names) == 33
    assert "Amount_log" in feat_names
    assert "Time_sin" in feat_names
    assert "Time_cos" in feat_names
    assert len(X_tr) == 120
    assert len(X_val) == 40
    assert len(X_te) == 40

    # Verify chronological ordering on raw unscaled Time column (index 0 in unscaled space)
    time_idx = feat_names.index("Time")
    raw_tr_time = scaler.inverse_transform(X_tr)[:, time_idx]
    raw_val_time = scaler.inverse_transform(X_val)[:, time_idx]
    raw_te_time = scaler.inverse_transform(X_te)[:, time_idx]
    assert raw_tr_time.max() <= raw_val_time.min() + 1e-2
    assert raw_val_time.max() <= raw_te_time.min() + 1e-2


def test_model_builders_and_bilstm():
    """Verifies CNN, Bidirectional LSTM, and Transformer output bounded probabilities."""
    n_features = 33
    X_dummy = np.random.randn(4, n_features).astype("float32")

    cnn = build_cnn(n_features)
    lstm = build_lstm(n_features)
    transformer = build_transformer(n_features)

    # Confirm Bi-LSTM actually contains Bidirectional layers
    assert any(isinstance(layer, tf.keras.layers.Bidirectional) for layer in lstm.layers)

    for model in (cnn, lstm, transformer):
        out = model(X_dummy, training=False).numpy().ravel()
        assert out.shape == (4,)
        assert np.all((out >= 0.0) & (out <= 1.0))


def test_calibration_and_evaluate():
    """Verifies Platt calibration preserves shapes/bounds and evaluate calculates metrics."""
    rng = np.random.default_rng(7)
    y_val = np.array([0] * 90 + [1] * 10, dtype=float)
    y_te = np.array([0] * 45 + [1] * 5, dtype=float)

    val_preds = {
        "CNN": np.clip(y_val * 0.6 + rng.uniform(0.05, 0.3, size=100), 0.01, 0.99),
        "XGBoost": np.clip(y_val * 0.7 + rng.uniform(0.02, 0.2, size=100), 0.01, 0.99),
    }
    test_preds = {
        "CNN": np.clip(y_te * 0.6 + rng.uniform(0.05, 0.3, size=50), 0.01, 0.99),
        "XGBoost": np.clip(y_te * 0.7 + rng.uniform(0.02, 0.2, size=50), 0.01, 0.99),
    }

    oof_cal, test_cal, params = calibrate_base_predictions(val_preds, y_val, test_preds, seed=7)
    for name in ("CNN", "XGBoost"):
        assert oof_cal[name].shape == (100,)
        assert test_cal[name].shape == (50,)
        assert np.all((test_cal[name] >= 0.0) & (test_cal[name] <= 1.0))
        assert params[name]["coef"] > 0.0

    metrics = evaluate(y_te, test_cal["XGBoost"], threshold=0.5)
    for key in ("Sensitivity", "Specificity", "Precision", "F1", "AUC-ROC", "AUC-PR", "TP", "FP", "FN", "TN"):
        assert key in metrics
