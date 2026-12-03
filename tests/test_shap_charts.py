"""Unit tests for SHAP data extraction and chart/figure generation."""
import matplotlib.pyplot as plt
import pandas as pd
import pytest

from src.models.explainer import (
    get_batch_mean_shap_df,
    get_feature_shap_df,
    get_meta_shap_explanation,
    get_shap_explanation_object,
    init_explainers,
)
from src.models.features import get_raw_feature_names
from src.models.inference import load_artifacts, predict
from src.ui.charts import (
    build_batch_shap_chart,
    build_feature_shap_chart,
    build_meta_shap_chart,
    build_shap_waterfall_figure,
)


@pytest.fixture(scope="module")
def loaded_state():
    art = load_artifacts("results/models")
    assert art is not None
    explainers = init_explainers(art)
    return art, explainers


def test_single_shap_charts_and_waterfall(loaded_state):
    """Verifies meta-SHAP chart, feature-SHAP diverging chart, and Matplotlib waterfall."""
    art, explainers = loaded_state
    raw_names = get_raw_feature_names(art["feature_names"])
    row = {c: 0.0 for c in raw_names}
    row.update({"Time": 406.0, "Amount": 149.5, "V1": -2.31, "V14": -4.28})

    preds = predict(art, pd.DataFrame([row])).iloc[0]
    model_probs = {
        "1D-CNN": float(preds["1D-CNN"]),
        "Bi-LSTM": float(preds["Bi-LSTM"]),
        "Transformer": float(preds["Transformer"]),
        "XGBoost (Raw)": float(preds["XGBoost (Raw)"]),
    }

    meta_contribs = get_meta_shap_explanation(explainers["meta"], model_probs)
    meta_chart = build_meta_shap_chart(meta_contribs, dark=True)
    assert meta_chart is not None

    exp = get_shap_explanation_object(explainers["base"], art["scaler"], row, art["feature_names"])
    assert len(exp.values) == len(art["feature_names"])
    # Ensure unscaled Amount (149.5) is displayed rather than z-score
    amt_idx = art["feature_names"].index("Amount")
    assert float(exp.data[amt_idx]) == pytest.approx(149.5, rel=1e-4)

    feat_df = get_feature_shap_df(exp.values, art["feature_names"], row, top_k=10)
    assert len(feat_df) == 10
    assert set(["Feature", "SHAP Impact", "Abs Impact", "Feature Value", "Direction"]).issubset(feat_df.columns)
    feat_chart = build_feature_shap_chart(feat_df, dark=False)
    assert feat_chart is not None

    fig = build_shap_waterfall_figure(exp, max_display=10, dark=True)
    assert fig is not None
    plt.close(fig)


def test_batch_mean_shap_chart(loaded_state):
    """Verifies global batch Mean |SHAP| computation and Altair bar chart."""
    art, explainers = loaded_state
    raw_names = get_raw_feature_names(art["feature_names"])
    rows = [
        {c: (100.0 if c == "Time" else 25.0 if c == "Amount" else 0.1) for c in raw_names},
        {c: (400.0 if c == "Time" else 250.0 if c == "Amount" else -2.5) for c in raw_names},
    ]
    batch_df = pd.DataFrame(rows)

    batch_shap_df = get_batch_mean_shap_df(
        explainers["base"], art["scaler"], batch_df, art["feature_names"], top_k=12
    )
    assert len(batch_shap_df) == 12
    assert (batch_shap_df["Mean |SHAP|"] >= 0.0).all()

    chart = build_batch_shap_chart(batch_shap_df, dark=True)
    assert chart is not None
