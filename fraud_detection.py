"""AI-driven credit card fraud detection with a calibrated hybrid stacking ensemble.

Base learners : 1D-CNN, Bi-LSTM, Transformer encoder (Keras / TensorFlow), XGBoost
Meta-learner  : Regularized XGBoost trained on Platt-calibrated base probabilities

Enhancements:
- True Bidirectional LSTM architecture
- Shared feature engineering (log1p Amount and cyclical Time encoding)
- Optional chronological time-series split (prevents temporal data leakage)
- Separate early-stopping holdout + out-of-fold Platt scaling probability calibration
- Cross-validated meta-learner regularization preventing false-positive inflation
"""
import argparse
import json
import os
from typing import Dict, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import callbacks, layers, models
from xgboost import XGBClassifier

from src.models.custom_layers import PositionEmbedding
from src.models.features import engineer_features
from src.models.inference import apply_platt_calibration


# ----------------------------------------------------------------------------
# Data Loading & Splitting
# ----------------------------------------------------------------------------
def load_and_split(
    path: str,
    seed: int,
    sample: int = None,
    split_mode: str = "stratified",
    engineer: bool = False
):
    """Load CSV and split into 60/20/20 train/validation/test sets."""
    df = pd.read_csv(path)
    if sample:
        df = df.sample(n=min(sample, len(df)), random_state=seed)

    if engineer:
        df = engineer_features(df)

    if split_mode == "time" and "Time" in df.columns:
        df = df.sort_values(by="Time").reset_index(drop=True)
        n = len(df)
        n_tr = int(n * 0.6)
        n_val = int(n * 0.2)

        train_df = df.iloc[:n_tr]
        val_df = df.iloc[n_tr:n_tr + n_val]
        test_df = df.iloc[n_tr + n_val:]

        y_tr = train_df["Class"].values.astype("float32")
        X_tr = train_df.drop(columns=["Class"]).values.astype("float32")
        y_val = val_df["Class"].values.astype("float32")
        X_val = val_df.drop(columns=["Class"]).values.astype("float32")
        y_te = test_df["Class"].values.astype("float32")
        X_te = test_df.drop(columns=["Class"]).values.astype("float32")
    else:
        y = df["Class"].values.astype("float32")
        X = df.drop(columns=["Class"]).values.astype("float32")
        X_tr, X_tmp, y_tr, y_tmp = train_test_split(
            X, y, test_size=0.4, stratify=y, random_state=seed
        )
        X_val, X_te, y_val, y_te = train_test_split(
            X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=seed
        )

    scaler = StandardScaler().fit(X_tr)
    feature_names = df.drop(columns=["Class"]).columns.tolist()

    return (
        scaler.transform(X_tr).astype("float32"), y_tr,
        scaler.transform(X_val).astype("float32"), y_val,
        scaler.transform(X_te).astype("float32"), y_te,
        scaler, feature_names
    )


# ----------------------------------------------------------------------------
# Base Learner Architectures
# ----------------------------------------------------------------------------
def build_cnn(n_features: int) -> models.Model:
    """1D-CNN with multi-scale convolutional feature maps."""
    inp = layers.Input(shape=(n_features,))
    x = layers.Reshape((n_features, 1))(inp)
    for f in (32, 64, 128):
        x = layers.Conv1D(f, 3, padding="same", activation="relu")(x)
        x = layers.MaxPooling1D(2, padding="same")(x)
    x = layers.Flatten()(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    return _compile(models.Model(inp, out), lr=1e-3)


def build_lstm(n_features: int) -> models.Model:
    """True Bidirectional LSTM capturing forward & backward feature dependencies."""
    inp = layers.Input(shape=(n_features,))
    x = layers.Reshape((n_features, 1))(inp)
    x = layers.Bidirectional(layers.LSTM(48))(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(32, activation="relu")(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    return _compile(models.Model(inp, out), lr=1.5e-3)


def build_transformer(
    n_features: int, d_model: int = 24, heads: int = 4, n_layers: int = 1, ff_dim: int = 64
) -> models.Model:
    """Transformer encoder modeling all-to-all feature interactions."""
    inp = layers.Input(shape=(n_features,))
    x = layers.Reshape((n_features, 1))(inp)
    x = layers.Dense(d_model)(x)
    x = PositionEmbedding(n_features, d_model)(x)
    for _ in range(n_layers):
        a = layers.MultiHeadAttention(num_heads=heads, key_dim=d_model // heads)(x, x)
        x = layers.LayerNormalization(epsilon=1e-6)(x + layers.Dropout(0.1)(a))
        f = layers.Dense(ff_dim, activation="relu")(x)
        f = layers.Dense(d_model)(f)
        x = layers.LayerNormalization(epsilon=1e-6)(x + layers.Dropout(0.1)(f))
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(32, activation="relu")(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    return _compile(models.Model(inp, out), lr=1e-3)


def _compile(model: models.Model, lr: float) -> models.Model:
    model.compile(
        optimizer=tf.keras.optimizers.Adam(lr),
        loss="binary_crossentropy",
        metrics=[
            tf.keras.metrics.AUC(name="auc"),
            tf.keras.metrics.AUC(name="prauc", curve="PR")
        ]
    )
    return model


def train_keras(
    model: models.Model,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_es: np.ndarray,
    y_es: np.ndarray,
    epochs: int,
    batch_size: int,
    weight_dampening: float = 0.20,
) -> models.Model:
    """Fits Keras model using a dedicated early-stopping set and tempered class weights."""
    cw = compute_class_weight("balanced", classes=np.array([0.0, 1.0]), y=y_tr)
    w1 = float(cw[1] * weight_dampening)
    stop = callbacks.EarlyStopping(
        monitor="val_prauc", mode="max", patience=3, restore_best_weights=True
    )
    model.fit(
        X_tr, y_tr,
        validation_data=(X_es, y_es),
        epochs=epochs,
        batch_size=batch_size,
        class_weight={0: 1.0, 1: max(w1, 4.0)},
        callbacks=[stop],
        verbose=2
    )
    return model


# ----------------------------------------------------------------------------
# Probability Calibration (Platt Scaling in Log-Odds Space)
# ----------------------------------------------------------------------------
def _fit_platt_params(probs: np.ndarray, y_true: np.ndarray) -> Dict[str, float]:
    """Fits monotonic Platt scaling parameters on logit-transformed probabilities."""
    if len(np.unique(y_true)) < 2:
        return {"coef": 1.0, "intercept": 0.0}
    clipped = np.clip(probs, 1e-6, 1.0 - 1e-6)
    logits = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)
    lr = LogisticRegression(C=1.0, solver="lbfgs")
    lr.fit(logits, y_true.astype(int))
    coef = max(float(lr.coef_[0][0]), 0.05)
    intercept = float(lr.intercept_[0])
    return {"coef": coef, "intercept": intercept}


def calibrate_base_predictions(
    val_preds: Dict[str, np.ndarray],
    y_val: np.ndarray,
    test_preds: Dict[str, np.ndarray],
    seed: int = 42,
    n_splits: int = 5,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, Dict[str, float]]]:
    """Produces out-of-fold calibrated validation predictions and full-fit test predictions."""
    n_pos = int(y_val.sum())
    eff_splits = min(n_splits, max(n_pos, 2))
    oof_cal = {name: np.zeros_like(preds) for name, preds in val_preds.items()}

    if n_pos >= 2 and eff_splits >= 2:
        skf = StratifiedKFold(n_splits=eff_splits, shuffle=True, random_state=seed)
        for tr_idx, hold_idx in skf.split(np.zeros(len(y_val)), y_val):
            for name, preds in val_preds.items():
                params = _fit_platt_params(preds[tr_idx], y_val[tr_idx])
                oof_cal[name][hold_idx] = apply_platt_calibration(
                    preds[hold_idx], params["coef"], params["intercept"]
                )
    else:
        for name, preds in val_preds.items():
            oof_cal[name] = preds.copy()

    calibrators = {}
    test_cal = {}
    for name, preds in val_preds.items():
        params = _fit_platt_params(preds, y_val)
        calibrators[name] = params
        test_cal[name] = apply_platt_calibration(
            test_preds[name], params["coef"], params["intercept"]
        )

    return oof_cal, test_cal, calibrators


def _select_best_meta_spw(Z_val: np.ndarray, y_val: np.ndarray, threshold: float, seed: int) -> float:
    """Selects optimal meta scale_pos_weight via stratified CV on validation probabilities."""
    n_pos = int(y_val.sum())
    if n_pos < 3:
        return 1.0
    n_splits = min(3, n_pos)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    best_spw, best_f1 = 1.0, -1.0

    for spw in (1.0, 2.0, 4.0, 8.0):
        oof_p = np.zeros(len(y_val), dtype="float32")
        for tr_idx, va_idx in skf.split(Z_val, y_val):
            m = XGBClassifier(
                n_estimators=60,
                max_depth=2,
                learning_rate=0.05,
                subsample=0.85,
                colsample_bytree=0.85,
                min_child_weight=0.05,
                reg_lambda=3.0,
                scale_pos_weight=spw,
                eval_metric="aucpr",
                random_state=seed,
                n_jobs=-1,
            )
            m.fit(Z_val[tr_idx], y_val[tr_idx])
            oof_p[va_idx] = m.predict_proba(Z_val[va_idx])[:, 1]
        score = f1_score(y_val, (oof_p >= threshold).astype(int), zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_spw = spw
    return best_spw


# ----------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------
def evaluate(y_true, prob, threshold: float = 0.5) -> dict:
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    prec = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * prec * sens / (prec + sens) if prec + sens else 0.0
    return {
        "Sensitivity": sens,
        "Specificity": spec,
        "Precision": prec,
        "F1": f1,
        "AUC-ROC": roc_auc_score(y_true, prob),
        "AUC-PR": average_precision_score(y_true, prob),
        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn)
    }


# ----------------------------------------------------------------------------
# Main Pipeline
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="creditcard.csv")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=2048)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--sample", type=int, default=None, help="use a subset of rows (fast smoke test)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split-mode", choices=["stratified", "time"], default="time")
    ap.add_argument("--engineer", action="store_true", help="engineer cyclical time and log amount")
    ap.add_argument("--no-calibrate", action="store_true", help="disable Platt probability calibration")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)

    X_tr, y_tr, X_val, y_val, X_te, y_te, scaler, feature_names = load_and_split(
        args.data, args.seed, args.sample, args.split_mode, args.engineer
    )

    if args.split_mode == "time":
        es_cut = int(len(X_tr) * 0.85)
        X_tr_sub, y_tr_sub = X_tr[:es_cut], y_tr[:es_cut]
        X_es, y_es = X_tr[es_cut:], y_tr[es_cut:]
    else:
        X_tr_sub, X_es, y_tr_sub, y_es = train_test_split(
            X_tr, y_tr, test_size=0.15, stratify=y_tr, random_state=args.seed
        )

    n_feat = X_tr.shape[1]
    print(f"train={len(X_tr_sub)} es={len(X_es)} val={len(X_val)} test={len(X_te)} "
          f"| frauds train/es/val/test = {int(y_tr_sub.sum())}/{int(y_es.sum())}/{int(y_val.sum())}/{int(y_te.sum())}")

    # 1) Base deep learners
    builders = {
        "CNN": build_cnn,
        "LSTM": build_lstm,
        "Transformer": build_transformer,
    }
    val_preds, test_preds, trained = {}, {}, {}
    for name, build in builders.items():
        print(f"\n=== Training {name} ===")
        m = train_keras(build(n_feat), X_tr_sub, y_tr_sub, X_es, y_es, args.epochs, args.batch_size)
        val_preds[name] = m(X_val, training=False).numpy().ravel() if len(X_val) <= 4096 else m.predict(X_val, batch_size=4096, verbose=0).ravel()
        test_preds[name] = m(X_te, training=False).numpy().ravel() if len(X_te) <= 4096 else m.predict(X_te, batch_size=4096, verbose=0).ravel()
        trained[name] = m

    # 2) XGBoost baseline (raw/engineered features, early-stopped on X_es)
    spw = (y_tr_sub == 0).sum() / max((y_tr_sub == 1).sum(), 1)
    xgb_base = XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.06,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=2.0,
        scale_pos_weight=spw,
        eval_metric="aucpr",
        early_stopping_rounds=25,
        random_state=args.seed,
        n_jobs=-1,
    )
    xgb_base.fit(X_tr_sub, y_tr_sub, eval_set=[(X_es, y_es)], verbose=False)
    val_preds["XGBoost"] = xgb_base.predict_proba(X_val)[:, 1]
    test_preds["XGBoost"] = xgb_base.predict_proba(X_te)[:, 1]

    # 3) Probability calibration on unseen validation set
    calibrators_for_inference = None
    if not args.no_calibrate:
        val_cal, test_cal, cal_params = calibrate_base_predictions(
            val_preds, y_val, test_preds, seed=args.seed
        )
        name_map = {
            "CNN": "1D-CNN",
            "LSTM": "Bi-LSTM",
            "Transformer": "Transformer",
            "XGBoost": "XGBoost (Raw)",
        }
        calibrators_for_inference = {name_map[k]: v for k, v in cal_params.items()}
        val_stack_src, test_stack_src = val_cal, test_cal
    else:
        val_stack_src, test_stack_src = val_preds, test_preds

    # 4) Meta-learner: Regularized XGBoost on calibrated base probabilities
    names = list(builders) + ["XGBoost"]
    Z_val = np.column_stack([val_stack_src[n] for n in names])
    Z_te = np.column_stack([test_stack_src[n] for n in names])

    best_spw = _select_best_meta_spw(Z_val, y_val, args.threshold, args.seed)
    print(f"\n=== Training Meta XGBoost (selected scale_pos_weight={best_spw}) ===")
    meta = XGBClassifier(
        n_estimators=60,
        max_depth=2,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        min_child_weight=0.05,
        reg_lambda=3.0,
        scale_pos_weight=best_spw,
        eval_metric="aucpr",
        random_state=args.seed,
        n_jobs=-1,
    ).fit(Z_val, y_val)

    eval_preds = {
        "CNN": test_stack_src["CNN"],
        "LSTM": test_stack_src["LSTM"],
        "Transformer": test_stack_src["Transformer"],
        "XGBoost": test_stack_src["XGBoost"],
        "Stacking Ensemble": meta.predict_proba(Z_te)[:, 1],
    }

    # 5) Evaluate on untouched test set
    rows = {n: evaluate(y_te, p, args.threshold) for n, p in eval_preds.items()}
    res = pd.DataFrame(rows).T
    res[["TP", "FP", "FN", "TN"]] = res[["TP", "FP", "FN", "TN"]].astype(int)
    print("\n=== TEST SET RESULTS ===")
    print(res.round(4).to_string())
    res.round(4).to_csv(os.path.join(args.out, "results.csv"))

    # 6) ROC and Precision-Recall plots
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    for n, p in eval_preds.items():
        fpr, tpr, _ = roc_curve(y_te, p)
        ax[0].plot(fpr, tpr, label=f"{n} (AUC={roc_auc_score(y_te, p):.3f})")
        pr, rc, _ = precision_recall_curve(y_te, p)
        ax[1].plot(rc, pr, label=f"{n} (AP={average_precision_score(y_te, p):.3f})")
    ax[0].plot([0, 1], [0, 1], "k--")
    ax[0].set(xlabel="False Positive Rate", ylabel="True Positive Rate", title="ROC curves")
    ax[1].set(xlabel="Recall", ylabel="Precision", title="Precision-Recall curves")
    for a in ax:
        a.legend(loc="lower right" if a is ax[0] else "lower left")
        a.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, "curves.png"), dpi=150)
    plt.close(fig)

    # 7) Save everything required by inference services & Streamlit demo
    models_dir = os.path.join(args.out, "models")
    os.makedirs(models_dir, exist_ok=True)
    for name, m in trained.items():
        m.save(os.path.join(models_dir, f"{name.lower()}.keras"))
    xgb_base.save_model(os.path.join(models_dir, "xgb_base.json"))
    meta.save_model(os.path.join(models_dir, "meta_xgb.json"))
    joblib.dump(scaler, os.path.join(models_dir, "scaler.pkl"))
    with open(os.path.join(models_dir, "feature_names.json"), "w") as f:
        json.dump(feature_names, f)

    cal_path = os.path.join(models_dir, "calibrators.json")
    if calibrators_for_inference is not None:
        with open(cal_path, "w") as f:
            json.dump(calibrators_for_inference, f, indent=2)
    elif os.path.exists(cal_path):
        os.remove(cal_path)

    run_config = vars(args).copy()
    run_config.update({
        "train_rows": int(len(X_tr_sub)),
        "es_rows": int(len(X_es)),
        "val_rows": int(len(X_val)),
        "test_rows": int(len(X_te)),
        "calibrated": not args.no_calibrate,
        "meta_scale_pos_weight": float(best_spw),
    })
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(run_config, f, indent=2)
    print(f"\nSaved calibrated models and results to '{args.out}/'")


if __name__ == "__main__":
    main()
