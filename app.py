"""AI Credit Card Fraud Detection Using Hybrid Ensemble Model.

Executive dashboard for multi-learner neural-stacking ensemble:
1D-CNN + Bi-LSTM + Transformer + XGBoost Meta-Learner.
"""
import json
import os
import time

import altair as alt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.models.features import get_raw_feature_names
from src.models.inference import load_artifacts, predict, get_risk_tier
from src.models.explainer import (
    init_explainers,
    get_meta_shap_explanation,
    get_shap_explanation_object,
    get_feature_shap_df,
    get_batch_mean_shap_df,
    get_top_drivers,
)
from src.ui.styles import get_full_css
from src.ui.charts import (
    configure_chart_theme,
    build_model_comparison_bar,
    build_meta_shap_chart,
    build_feature_shap_chart,
    build_batch_shap_chart,
    build_shap_waterfall_figure,
)
from src.ui.components import (
    render_hero_banner,
    render_kpi_cards,
    render_confusion_pills,
    render_verdict_card,
    render_model_score_pills,
    render_meta_shap_contributions,
    render_shap_drivers,
)

# ----------------------------------------------------------------------------
# Page Config & Branding
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Credit Card Fraud Detection Using Hybrid Ensemble Model",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODELS_DIR = "results/models"
RESULTS_CSV = "results/results.csv"
CONFIG_JSON = "results/config.json"
CURVES_PNG = "results/curves.png"
SAMPLE_CSV = "sample_real.csv"

TIER_DOMAIN = ["✅ CLEAN", "🔍 MONITOR", "⚠️ HIGH RISK", "🚨 CRITICAL"]
TIER_COLORS = ["#10B981", "#3B82F6", "#F59E0B", "#EF4444"]

# ----------------------------------------------------------------------------
# Theme Management State
# ----------------------------------------------------------------------------
if "theme_mode" not in st.session_state:
    st.session_state["theme_mode"] = "🌙 Black Mode"

# ----------------------------------------------------------------------------
# Sidebar Control Deck - Theme Switcher & Header
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("""
        <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 12px;">
            <span style="font-size: 1.8rem;">💳</span>
            <div>
                <div style="font-size: 1.05rem; font-weight: 800; letter-spacing: -0.01em; color: var(--text-primary); line-height: 1.2;">AI Fraud Detection</div>
                <div style="font-size: 0.70rem; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.05em; font-weight: 600;">Hybrid Ensemble Model</div>
            </div>
        </div>
    """, unsafe_allow_html=True)

    st.markdown("<div style='font-size: 0.76rem; font-weight: 700; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 6px;'>🌓 APPEARANCE THEME</div>", unsafe_allow_html=True)

    theme_choice = st.radio(
        "Appearance Theme",
        options=["🌙 Black Mode", "☀️ Light Mode"],
        index=0 if st.session_state["theme_mode"] == "🌙 Black Mode" else 1,
        horizontal=True,
        key="theme_mode_selector",
        label_visibility="collapsed",
        help="Toggle between Cyber-Fintech Pitch Black Mode and Crisp High-Contrast Light Mode"
    )

    if theme_choice != st.session_state["theme_mode"]:
        st.session_state["theme_mode"] = theme_choice
        st.rerun()

is_dark = (st.session_state["theme_mode"] == "🌙 Black Mode")
theme_label = "DEEP CYBER BLACK" if is_dark else "CRISP LIGHT"

# Apply CSS Design System
st.markdown(get_full_css(is_dark), unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# Load Model Artifacts & Metadata
# ----------------------------------------------------------------------------
@st.cache_resource
def get_cached_artifacts():
    return load_artifacts(MODELS_DIR)


art = get_cached_artifacts()
if art is None:
    st.error(
        f"⚠️ **Model Artifacts Missing in `{MODELS_DIR}/`**\n\n"
        "Please generate the model weights first:\n"
        "```bash\npython fraud_detection.py --data creditcard.csv --epochs 15\n```\n"
        "Then restart this application."
    )
    st.stop()


@st.cache_resource
def get_cached_explainers(_art):
    return init_explainers(_art)


explainers = get_cached_explainers(art)
raw_features = get_raw_feature_names(art["feature_names"])

run_cfg = {}
if os.path.exists(CONFIG_JSON):
    with open(CONFIG_JSON, "r") as f:
        run_cfg = json.load(f)

results_df = None
if os.path.exists(RESULTS_CSV):
    results_df = pd.read_csv(RESULTS_CSV, index_col=0)

# ----------------------------------------------------------------------------
# Sidebar Continued: Threshold & Telemetry
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("<hr style='border: 0; border-top: 1px solid var(--border-divider); margin: 16px 0;'>", unsafe_allow_html=True)
    st.markdown("<div style='font-size: 0.76rem; font-weight: 700; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 6px;'>🎯 SENSITIVITY CALIBRATION</div>", unsafe_allow_html=True)

    threshold = st.slider(
        "Ensemble Decision Threshold",
        min_value=0.05,
        max_value=0.95,
        value=0.50,
        step=0.01,
        help="Transactions with Ensemble Fraud Probability >= this threshold are flagged for immediate quarantine."
    )

    st.markdown(f"""
        <div style="background: var(--box-subtle-bg); border: 1px solid var(--box-subtle-border); border-radius: 10px; padding: 10px 14px; margin-top: 8px;">
            <div style="font-size: 0.72rem; color: var(--text-muted); font-weight: 600;">ACTIVE POLICY</div>
            <div style="font-size: 0.88rem; font-weight: 700; color: var(--primary-cyan); margin-top: 2px;">
                {'Aggressive Quarantine' if threshold < 0.35 else ('Balanced Enterprise' if threshold <= 0.65 else 'Conservative / Low Friction')}
            </div>
            <div style="font-size: 0.70rem; color: var(--text-dim); margin-top: 4px;">
                Threshold: <span style="font-family: 'JetBrains Mono', monospace; font-weight: 600;">{threshold:.2f}</span>
            </div>
        </div>
    """, unsafe_allow_html=True)

    cal_badge = "Platt Calibrated" if art.get("calibrators") else "Uncalibrated"
    st.markdown("<hr style='border: 0; border-top: 1px solid var(--border-divider); margin: 16px 0;'>", unsafe_allow_html=True)
    st.markdown(f"""
        <div style="font-size: 0.72rem; color: var(--text-muted); line-height: 1.6;">
            <div><b>Pipeline:</b> Hybrid Stacking v2.4 ({cal_badge})</div>
            <div><b>Base:</b> 1D-CNN + Bi-LSTM + Transformer + XGBoost</div>
            <div><b>Meta:</b> Gradient Boosted Decision Forest</div>
            <div><b>Features:</b> {len(art['feature_names'])} ({'Engineered' if len(art['feature_names']) > 30 else 'Standard'})</div>
        </div>
    """, unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# Executive Top Telemetry Banner
# ----------------------------------------------------------------------------
render_hero_banner(theme_label, threshold)

# ----------------------------------------------------------------------------
# Main Navigation Tabs
# ----------------------------------------------------------------------------
tab_batch, tab_single, tab_arch, tab_policy = st.tabs([
    "📊 Batch Audit & Stream Scanner",
    "⚡ Real-Time Single Transaction Inspector",
    "🔬 Model Architecture & Benchmarks",
    "🛡️ Decision Rules & Financial Impact",
])


# ============================================================================
# TAB 1: Batch Scoring & Quarantine Stream
# ============================================================================
with tab_batch:
    st.markdown("""
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 14px;">
            <div>
                <h3 style="margin: 0; font-size: 1.25rem; font-weight: 700;">Transaction Batch Audit</h3>
                <div style="font-size: 0.85rem; color: var(--text-muted);">Analyze high-volume transaction payloads through the multi-learner ensemble.</div>
            </div>
        </div>
    """, unsafe_allow_html=True)

    col_src1, col_src2 = st.columns([1.2, 2])
    with col_src1:
        data_source = st.radio(
            "Select Data Payload:",
            ["⚡ Built-in Audit Sample (Real Fraud Cases)", "📤 Upload Custom CSV"],
            horizontal=False,
        )

    df_to_score = None
    if "Built-in" in data_source:
        if os.path.exists(SAMPLE_CSV):
            df_to_score = pd.read_csv(SAMPLE_CSV)
            st.success(f"✓ Loaded `{SAMPLE_CSV}` with **{len(df_to_score)}** transactions ready for inference.")
        else:
            st.error(f"Sample file `{SAMPLE_CSV}` not found in root folder.")
    else:
        uploaded_file = st.file_uploader("Upload CSV formatted with V1-V28, Time, Amount", type=["csv"])
        if uploaded_file is not None:
            df_to_score = pd.read_csv(uploaded_file)

    if df_to_score is not None:
        missing_cols = [c for c in raw_features if c not in df_to_score.columns]
        if missing_cols:
            st.error(f"❌ Input CSV is missing required model features: `{missing_cols}`")
        else:
            try:
                t_start = time.perf_counter()
                with st.spinner("Executing neural-tree ensemble inference..."):
                    predictions_df = predict(art, df_to_score)
                infer_duration = (time.perf_counter() - t_start) * 1000
            except ValueError as err:
                st.error(f"❌ Invalid input values in dataset: {err}")
                predictions_df = None

            if predictions_df is not None:
                scored_df = pd.concat([df_to_score.reset_index(drop=True), predictions_df], axis=1)
                scored_df["Flagged"] = scored_df["Ensemble"] >= threshold
                scored_df["Risk Tier"] = [
                    get_risk_tier(float(p), threshold)[0] for p in scored_df["Ensemble"]
                ]

                n_total = len(scored_df)
                n_flagged = int(scored_df["Flagged"].sum())
                flag_rate = n_flagged / n_total if n_total > 0 else 0.0

                total_volume = float(scored_df["Amount"].sum()) if "Amount" in scored_df.columns else 0.0
                flagged_volume = float(scored_df.loc[scored_df["Flagged"], "Amount"].sum()) if "Amount" in scored_df.columns else 0.0

                base_cols = ["1D-CNN", "Bi-LSTM", "Transformer", "XGBoost (Raw)"]
                base_votes = (scored_df[base_cols] >= threshold).sum(axis=1)
                consensus_agreed = float(((base_votes >= 2) == scored_df["Flagged"]).mean())

                render_kpi_cards(
                    n_total=n_total,
                    infer_duration_ms=infer_duration,
                    n_flagged=n_flagged,
                    flag_rate=flag_rate,
                    threshold=threshold,
                    flagged_volume=flagged_volume,
                    total_volume=total_volume,
                    consensus_agreed=consensus_agreed,
                )

                vis_c1, vis_c2 = st.columns(2)
                with vis_c1:
                    hist_chart = alt.Chart(scored_df).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
                        x=alt.X("Ensemble:Q", bin=alt.Bin(maxbins=25), title="Ensemble Fraud Probability Score"),
                        y=alt.Y("count()", title="Transaction Volume"),
                        color=alt.Color("Risk Tier:N", scale=alt.Scale(domain=TIER_DOMAIN, range=TIER_COLORS)),
                        tooltip=["count()", alt.Tooltip("Risk Tier:N")]
                    ).properties(title="Risk Score Probability Spectrum", height=280)
                    st.altair_chart(configure_chart_theme(hist_chart, is_dark), use_container_width=True)

                with vis_c2:
                    if "Amount" in scored_df.columns:
                        scatter_chart = alt.Chart(scored_df).mark_circle(size=60, opacity=0.8).encode(
                            x=alt.X("Amount:Q", title="Transaction Amount ($)", scale=alt.Scale(type="symlog")),
                            y=alt.Y("Ensemble:Q", title="Ensemble Fraud Risk", scale=alt.Scale(domain=[0, 1])),
                            color=alt.Color("Risk Tier:N", scale=alt.Scale(domain=TIER_DOMAIN, range=TIER_COLORS)),
                            tooltip=["Amount:Q", "Ensemble:Q", "Risk Tier:N"]
                        ).properties(title="Exposure vs Risk Score (SymLog Scale)", height=280)
                        st.altair_chart(configure_chart_theme(scatter_chart, is_dark), use_container_width=True)

                with st.expander("🔍 Global Explainable AI (Mean |SHAP| Across Batch)", expanded=True):
                    batch_shap_df = get_batch_mean_shap_df(
                        explainers["base"], art["scaler"], df_to_score, art["feature_names"], top_k=12
                    )
                    st.altair_chart(build_batch_shap_chart(batch_shap_df, is_dark), use_container_width=True)

                st.markdown("<h4 style='font-size: 1.05rem; font-weight: 700; margin-top: 20px;'>Quarantine Stream & Risk Inspector</h4>", unsafe_allow_html=True)
                filter_tier = st.selectbox(
                    "Filter stream view:",
                    [
                        "All Transactions",
                        "🚨 Critical Only (>= 0.85)",
                        "⚠️ High Risk & Critical (>= Threshold)",
                        "🔍 Monitor & Above",
                        "✅ Clean Only",
                    ],
                    index=0
                )

                filtered_df = scored_df.copy()
                if "Critical Only" in filter_tier:
                    filtered_df = filtered_df[filtered_df["Risk Tier"] == "🚨 CRITICAL"]
                elif "High Risk" in filter_tier:
                    filtered_df = filtered_df[filtered_df["Risk Tier"].isin(["⚠️ HIGH RISK", "🚨 CRITICAL"])]
                elif "Monitor" in filter_tier:
                    filtered_df = filtered_df[filtered_df["Risk Tier"] != "✅ CLEAN"]
                elif "Clean Only" in filter_tier:
                    filtered_df = filtered_df[filtered_df["Risk Tier"] == "✅ CLEAN"]

                display_cols = ["Risk Tier", "Ensemble", "1D-CNN", "Bi-LSTM", "Transformer", "XGBoost (Raw)", "Amount"] + [c for c in ["Class", "Time"] if c in filtered_df.columns]
                st.dataframe(
                    filtered_df[display_cols].sort_values("Ensemble", ascending=False).style.format({
                        "Ensemble": "{:.2%}",
                        "1D-CNN": "{:.2%}",
                        "Bi-LSTM": "{:.2%}",
                        "Transformer": "{:.2%}",
                        "XGBoost (Raw)": "{:.2%}",
                        "Amount": "${:,.2f}",
                    }).background_gradient(subset=["Ensemble"], cmap="Reds", vmin=0, vmax=1),
                    use_container_width=True,
                    height=320,
                )

                if "Class" in df_to_score.columns:
                    from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
                    y_true = df_to_score["Class"].astype(int).values
                    y_pred = scored_df["Flagged"].astype(int).values

                    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
                    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
                    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                    auc_roc = roc_auc_score(y_true, scored_df["Ensemble"])
                    auc_pr = average_precision_score(y_true, scored_df["Ensemble"])
                    f1_score = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0

                    st.markdown("<hr style='border: 0; border-top: 1px solid var(--border-divider); margin: 24px 0;'>", unsafe_allow_html=True)
                    st.markdown("#### 🎯 Ground Truth Audit (Class Label Present)")

                    gt1, gt2, gt3, gt4, gt5, gt6 = st.columns(6)
                    gt1.metric("Sensitivity (Recall)", f"{recall:.2%}")
                    gt2.metric("Specificity", f"{specificity:.2%}")
                    gt3.metric("Precision", f"{precision:.2%}")
                    gt4.metric("F1-Score", f"{f1_score:.3f}")
                    gt5.metric("AUC-ROC", f"{auc_roc:.3f}")
                    gt6.metric("AUC-PR", f"{auc_pr:.3f}")

                    render_confusion_pills(int(tp), int(fp), int(fn), int(tn))

                st.markdown("<div style='margin-top: 18px;'></div>", unsafe_allow_html=True)
                st.download_button(
                    label="📥 Download Scored Audit Report (CSV)",
                    data=scored_df.to_csv(index=False),
                    file_name="sentinel_scored_audit.csv",
                    mime="text/csv",
                )


# ============================================================================
# TAB 2: Real-Time Single Transaction Inspector & Simulator
# ============================================================================
with tab_single:
    st.markdown("""
        <div>
            <h3 style="margin: 0; font-size: 1.25rem; font-weight: 700;">Real-Time Transaction Inspector</h3>
            <div style="font-size: 0.85rem; color: var(--text-muted); margin-bottom: 14px;">
                Inspect individual transactions in real-time or test pre-configured fraud / legitimate profiles.
            </div>
        </div>
    """, unsafe_allow_html=True)

    PRESETS = {
        "🚨 Card Skimming Attack (Confirmed Fraud)": {
            "Time": 406.0, "Amount": 0.0,
            "V1": -2.312, "V2": 1.952, "V3": -1.610, "V4": 3.998, "V5": -0.522, "V6": -1.427,
            "V7": -2.537, "V8": 1.392, "V9": -2.770, "V10": -2.772, "V11": 3.202, "V12": -2.899,
            "V13": -0.595, "V14": -4.289, "V15": 0.390, "V16": -1.141, "V17": -2.830, "V18": -0.017,
            "V19": 0.417, "V20": 0.127, "V21": 0.517, "V22": -0.035, "V23": -0.465, "V24": 0.320,
            "V25": 0.045, "V26": 0.178, "V27": 0.261, "V28": -0.143
        },
        "🚨 High-Value Midnight Theft (Confirmed Fraud)": {
            "Time": 4462.0, "Amount": 239.93,
            "V1": -2.303, "V2": 1.759, "V3": -0.360, "V4": 2.330, "V5": -0.822, "V6": -0.076,
            "V7": 0.562, "V8": -0.399, "V9": -0.238, "V10": -1.525, "V11": 2.033, "V12": -6.560,
            "V13": 0.023, "V14": -1.470, "V15": -0.699, "V16": -2.282, "V17": -4.782, "V18": -2.616,
            "V19": -1.334, "V20": -0.430, "V21": -0.294, "V22": -0.932, "V23": 0.173, "V24": -0.087,
            "V25": -0.156, "V26": -0.543, "V27": 0.040, "V28": -0.153
        },
        "✅ Verified Grocery Purchase (Legitimate)": {
            "Time": 78340.0, "Amount": 1.98,
            "V1": -0.815, "V2": 1.319, "V3": 1.329, "V4": 0.027, "V5": -0.285, "V6": -0.654,
            "V7": 0.322, "V8": 0.436, "V9": -0.704, "V10": -0.601, "V11": 0.097, "V12": 0.710,
            "V13": 0.779, "V14": 0.354, "V15": 0.953, "V16": -0.104, "V17": 0.129, "V18": -0.964,
            "V19": -0.477, "V20": -0.009, "V21": -0.129, "V22": -0.369, "V23": 0.091, "V24": 0.401,
            "V25": -0.261, "V26": 0.081, "V27": 0.162, "V28": 0.059
        },
        "✅ High-End Electronics Purchase (Legitimate)": {
            "Time": 73506.0, "Amount": 690.23,
            "V1": 0.144, "V2": -2.652, "V3": -1.021, "V4": -0.086, "V5": -1.189, "V6": -0.350,
            "V7": 0.655, "V8": -0.411, "V9": -0.795, "V10": 0.312, "V11": -1.508, "V12": -0.374,
            "V13": 0.245, "V14": 0.159, "V15": 0.122, "V16": -1.455, "V17": 0.040, "V18": 1.029,
            "V19": -0.365, "V20": 0.907, "V21": -0.092, "V22": -1.215, "V23": -0.709, "V24": -0.378,
            "V25": 0.288, "V26": 1.072, "V27": -0.200, "V28": 0.108
        }
    }

    preset_names = list(PRESETS.keys())
    active_profile = st.session_state.get("active_preset", preset_names[0])
    defaults = PRESETS[active_profile]

    for f in raw_features:
        if f"inp_{f}" not in st.session_state:
            st.session_state[f"inp_{f}"] = float(defaults.get(f, 0.0))

    st.markdown("<div style='font-size: 0.82rem; font-weight: 600; color: var(--text-muted); margin-bottom: 8px;'>QUICK SCENARIO PRESETS</div>", unsafe_allow_html=True)
    p_cols = st.columns(4)
    for idx, p_name in enumerate(preset_names):
        with p_cols[idx]:
            if st.button(p_name, key=f"btn_p_{idx}", use_container_width=True):
                st.session_state["active_preset"] = p_name
                for k, v in PRESETS[p_name].items():
                    st.session_state[f"inp_{k}"] = float(v)
                st.rerun()

    st.markdown("<hr style='border: 0; border-top: 1px solid var(--border-divider); margin: 18px 0;'>", unsafe_allow_html=True)

    col_in1, col_in2 = st.columns([1, 2])
    with col_in1:
        st.markdown("<div class='sentinel-card'>", unsafe_allow_html=True)
        st.markdown("<div style='font-size: 0.95rem; font-weight: 700; color: var(--primary-cyan); margin-bottom: 12px;'>💳 Transaction Context</div>", unsafe_allow_html=True)

        st.number_input("Transaction Amount ($)", min_value=0.0, max_value=25000.0, step=1.0, format="%.2f", key="inp_Amount")
        st.number_input("Timestamp Offset (seconds)", min_value=0.0, max_value=200000.0, step=100.0, key="inp_Time")

        st.markdown("<div style='margin-top: 16px; font-size: 0.8rem; color: var(--text-muted); font-weight: 600;'>PRIMARY ANOMALY INDICATORS</div>", unsafe_allow_html=True)
        key_anom = ["V14", "V10", "V12", "V17", "V4", "V11"]
        for feat in key_anom:
            if feat in raw_features:
                st.slider(f"{feat} Component", min_value=-25.0, max_value=25.0, step=0.1, key=f"inp_{feat}")

        with st.expander("🛠️ Secondary PCA Features (V1-V9, V13-V28)", expanded=False):
            sec_cols = st.columns(3)
            remaining_feats = [f for f in raw_features if f not in ["Time", "Amount"] + key_anom]
            for i, feat in enumerate(remaining_feats):
                with sec_cols[i % 3]:
                    st.number_input(feat, min_value=-25.0, max_value=25.0, step=0.1, key=f"inp_{feat}")
        st.markdown("</div>", unsafe_allow_html=True)

    with col_in2:
        row_dict = {f: float(st.session_state.get(f"inp_{f}", defaults.get(f, 0.0))) for f in raw_features}
        row_df = pd.DataFrame([row_dict])
        single_probs = predict(art, row_df).iloc[0]
        ens_prob = float(single_probs["Ensemble"])
        is_fraud = ens_prob >= threshold

        render_verdict_card(is_fraud, ens_prob)

        st.markdown("<div style='font-size: 0.88rem; font-weight: 700; color: var(--text-muted); margin-bottom: 8px;'>ENSEMBLE BASE-LEARNER DISCORDANCE</div>", unsafe_allow_html=True)
        models_meta = [
            ("1D-CNN", single_probs["1D-CNN"], "Spatial Convolution", "#06B6D4"),
            ("Bi-LSTM", single_probs["Bi-LSTM"], "Temporal Recurrence", "#818CF8"),
            ("Transformer", single_probs["Transformer"], "Self-Attention", "#C084FC"),
            ("XGBoost (Raw)", single_probs["XGBoost (Raw)"], "Boosted Trees", "#F472B6"),
        ]
        render_model_score_pills(models_meta)

        st.markdown("<div style='margin-top: 14px;'></div>", unsafe_allow_html=True)
        model_probs = {
            "1D-CNN": float(single_probs["1D-CNN"]),
            "Bi-LSTM": float(single_probs["Bi-LSTM"]),
            "Transformer": float(single_probs["Transformer"]),
            "XGBoost (Raw)": float(single_probs["XGBoost (Raw)"]),
            "Ensemble": ens_prob,
        }
        bar_chart = build_model_comparison_bar(model_probs, is_fraud, is_dark)
        st.altair_chart(bar_chart, use_container_width=True)

        st.markdown("<hr style='border: 0; border-top: 1px solid var(--border-divider); margin: 26px 0 20px 0;'>", unsafe_allow_html=True)
        st.markdown("""
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px; flex-wrap: wrap; gap: 8px;">
                <div>
                    <h4 style="margin: 0; font-size: 1.15rem; font-weight: 700; color: var(--text-primary);">
                        🔍 Explainable AI (XAI): Two-Level SHAP Attribution
                    </h4>
                    <div style="font-size: 0.82rem; color: var(--text-muted); margin-top: 3px;">
                        Stage 2 Meta-Learner SHAP shows how each model shaped the Ensemble verdict; Stage 1 SHAP shows top driving transaction features.
                    </div>
                </div>
                <span class="badge-pill" style="background: rgba(99, 102, 241, 0.15); color: #818CF8; border: 1px solid rgba(99, 102, 241, 0.3);">
                    ⚡ Dual TreeExplainer Active
                </span>
            </div>
        """, unsafe_allow_html=True)

        meta_contribs = get_meta_shap_explanation(explainers["meta"], model_probs)
        render_meta_shap_contributions(meta_contribs, is_dark)

        st.markdown("<div style='margin-top: 12px;'></div>", unsafe_allow_html=True)
        shap_exp = get_shap_explanation_object(explainers["base"], art["scaler"], row_dict, art["feature_names"])
        shap_vals = np.asarray(shap_exp.values)
        drivers = get_top_drivers(shap_vals, art["feature_names"], row_dict, top_k=3)
        render_shap_drivers(drivers["risk_drivers"], drivers["mitigating_factors"], is_dark)

        shap_g1, shap_g2 = st.columns(2)
        with shap_g1:
            st.altair_chart(build_meta_shap_chart(meta_contribs, is_dark), use_container_width=True)
        with shap_g2:
            feat_shap_df = get_feature_shap_df(shap_vals, art["feature_names"], row_dict, top_k=10)
            st.altair_chart(build_feature_shap_chart(feat_shap_df, is_dark), use_container_width=True)

        st.markdown("<div style='margin-top: 10px;'></div>", unsafe_allow_html=True)
        waterfall_fig = build_shap_waterfall_figure(shap_exp, max_display=10, dark=is_dark)
        st.pyplot(waterfall_fig, clear_figure=True)
        plt.close(waterfall_fig)


# ============================================================================
# TAB 3: Model Architecture & Benchmarks
# ============================================================================
with tab_arch:
    st.markdown("""
        <div>
            <h3 style="margin: 0; font-size: 1.25rem; font-weight: 700;">Deep Learning & Stacking Architecture</h3>
            <div style="font-size: 0.85rem; color: var(--text-muted); margin-bottom: 18px;">
                Architecture details and empirical performance metrics on the Kaggle European Cardholders dataset.
            </div>
        </div>
    """, unsafe_allow_html=True)

    meta_stage_bg = "rgba(14, 116, 144, 0.25)" if is_dark else "#E0F2FE"
    meta_stage_border = "rgba(6, 182, 212, 0.4)" if is_dark else "#7DD3FC"
    meta_sub_text = "#E0F2FE" if is_dark else "#0369A1"

    st.markdown(f"""
        <div class="sentinel-card">
            <div style="font-size: 0.95rem; font-weight: 700; color: var(--primary-cyan); margin-bottom: 14px;">🧠 Hybrid 2-Stage Stacking Topology</div>
            <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 14px; text-align: center;">
                <div class="arch-stage-card">
                    <div style="font-size: 0.72rem; color: var(--text-muted); font-weight: 700;">STAGE 1A</div>
                    <div style="font-size: 1rem; font-weight: 800; color: #06B6D4; margin: 4px 0;">1D-CNN</div>
                    <div style="font-size: 0.75rem; color: var(--text-dim);">Spatial Conv filters (32, 64, 128) + MaxPool + Dropout</div>
                </div>
                <div class="arch-stage-card">
                    <div style="font-size: 0.72rem; color: var(--text-muted); font-weight: 700;">STAGE 1B</div>
                    <div style="font-size: 1rem; font-weight: 800; color: #818CF8; margin: 4px 0;">Bi-LSTM</div>
                    <div style="font-size: 0.75rem; color: var(--text-dim);">Stacked Bidirectional Recurrent Units (48 & 48)</div>
                </div>
                <div class="arch-stage-card">
                    <div style="font-size: 0.72rem; color: var(--text-muted); font-weight: 700;">STAGE 1C</div>
                    <div style="font-size: 1rem; font-weight: 800; color: #C084FC; margin: 4px 0;">Transformer</div>
                    <div style="font-size: 0.75rem; color: var(--text-dim);">Position Embedding + Multi-Head Self-Attention (4 heads)</div>
                </div>
                <div class="arch-stage-card">
                    <div style="font-size: 0.72rem; color: var(--text-muted); font-weight: 700;">STAGE 1D</div>
                    <div style="font-size: 1rem; font-weight: 800; color: #F472B6; margin: 4px 0;">XGBoost Base</div>
                    <div style="font-size: 0.75rem; color: var(--text-dim);">Gradient Boosted Decision Trees trained on feature vector</div>
                </div>
                <div style="background: {meta_stage_bg}; padding: 14px; border-radius: 12px; border: 1px solid {meta_stage_border}; box-shadow: var(--card-shadow);">
                    <div style="font-size: 0.72rem; color: #0284C7; font-weight: 700;">STAGE 2 (META)</div>
                    <div style="font-size: 1rem; font-weight: 800; color: var(--primary-cyan); margin: 4px 0;">XGBoost Meta</div>
                    <div style="font-size: 0.75rem; color: {meta_sub_text};">Trained on Platt-calibrated base learner probabilities</div>
                </div>
            </div>
        </div>
    """, unsafe_allow_html=True)

    if results_df is not None:
        split_label = "Chronological time-based" if run_cfg.get("split_mode") == "time" else "Stratified"
        test_rows = run_cfg.get("test_rows")
        rows_desc = f"{test_rows:,}" if test_rows else "untouched"
        cal_desc = "Platt-calibrated" if run_cfg.get("calibrated") else "uncalibrated"

        st.markdown("#### 🏆 Independent Test-Set Benchmark Table")
        st.caption(f"{split_label} 60/20/20 split ({cal_desc}) evaluated on {rows_desc} holdout transactions.")

        highlight_bg = "#065F46" if is_dark else "#DCFCE7"
        st.dataframe(
            results_df.style.format({
                "Sensitivity": "{:.2%}",
                "Specificity": "{:.2%}",
                "Precision": "{:.2%}",
                "F1": "{:.3f}",
                "AUC-ROC": "{:.4f}",
                "AUC-PR": "{:.4f}",
                "TP": "{:,}", "FP": "{:,}", "FN": "{:,}", "TN": "{:,}"
            }).highlight_max(subset=["Sensitivity", "Specificity", "Precision", "F1", "AUC-ROC", "AUC-PR"], color=highlight_bg),
            use_container_width=True
        )

        st.markdown("<div style='margin-top: 14px;'></div>", unsafe_allow_html=True)
        chart_res = results_df.reset_index().rename(columns={"index": "Model"})
        melted_res = chart_res.melt(id_vars=["Model"], value_vars=["Sensitivity", "Precision", "F1", "AUC-ROC"], var_name="Metric", value_name="Score")

        perf_chart = alt.Chart(melted_res).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
            x=alt.X("Model:N", title=None, axis=alt.Axis(labelAngle=-15)),
            y=alt.Y("Score:Q", title="Metric Score (0-1)", scale=alt.Scale(domain=[0.0, 1.0])),
            color=alt.Color("Metric:N", scale=alt.Scale(
                domain=["Sensitivity", "Precision", "F1", "AUC-ROC"],
                range=["#EC4899", "#F59E0B", "#10B981", "#0284C7"]
            )),
            xOffset="Metric:N",
            tooltip=["Model:N", "Metric:N", alt.Tooltip("Score:Q", format=".2%")]
        ).properties(title="Model Performance Comparison (Sensitivity vs Precision vs F1 vs AUC-ROC)", height=300)
        st.altair_chart(configure_chart_theme(perf_chart, is_dark), use_container_width=True)

    if os.path.exists(CURVES_PNG):
        st.markdown("#### 📈 Empirical ROC and Precision-Recall Curves")
        st.image(CURVES_PNG, caption="Receiver Operating Characteristic (ROC) & Precision-Recall (PR) Curves generated by fraud_detection.py", use_container_width=True)


# ============================================================================
# TAB 4: Decision Rules & Policy Simulation
# ============================================================================
with tab_policy:
    st.markdown("""
        <div>
            <h3 style="margin: 0; font-size: 1.25rem; font-weight: 700;">Decision Rules & Financial Impact Simulator</h3>
            <div style="font-size: 0.85rem; color: var(--text-muted); margin-bottom: 18px;">
                Simulate business policy tiers, chargeback recovery, and cost savings from AI-driven fraud mitigation.
            </div>
        </div>
    """, unsafe_allow_html=True)

    ensemble_recall = 0.869
    if results_df is not None and "Stacking Ensemble" in results_df.index and "Sensitivity" in results_df.columns:
        ensemble_recall = float(results_df.loc["Stacking Ensemble", "Sensitivity"])

    sim_c1, sim_c2 = st.columns(2)
    with sim_c1:
        st.markdown("<div class='sentinel-card'>", unsafe_allow_html=True)
        st.markdown("<div style='font-size: 0.95rem; font-weight: 700; color: var(--primary-cyan); margin-bottom: 12px;'>🧮 Enterprise Volume Parameters</div>", unsafe_allow_html=True)

        monthly_volume = st.number_input("Monthly Transactions Audited", min_value=1000, max_value=50000000, value=250000, step=10000)
        avg_ticket = st.number_input("Average Transaction Amount ($)", min_value=5.0, max_value=5000.0, value=95.0, step=5.0)
        baseline_fraud_rate = st.slider("Baseline Fraud Rate (%)", min_value=0.01, max_value=2.00, value=0.17, step=0.01) / 100
        chargeback_fee = st.number_input("Merchant Bank Chargeback Fee ($ / incident)", min_value=10.0, max_value=100.0, value=25.0, step=5.0)
        st.markdown("</div>", unsafe_allow_html=True)

    with sim_c2:
        est_fraud_incidents = monthly_volume * baseline_fraud_rate
        est_fraud_dollars = est_fraud_incidents * avg_ticket
        est_chargeback_fines = est_fraud_incidents * chargeback_fee
        total_baseline_loss = est_fraud_dollars + est_chargeback_fines

        ai_prevented_fraud_dollars = est_fraud_dollars * ensemble_recall
        ai_prevented_fines = est_chargeback_fines * ensemble_recall
        total_savings = ai_prevented_fraud_dollars + ai_prevented_fines
        remaining_loss = total_baseline_loss - total_savings

        st.markdown(f"""
            <div class="sentinel-card" style="border-color: rgba(16, 185, 129, 0.45);">
                <div style="font-size: 0.95rem; font-weight: 700; color: #10B981; margin-bottom: 12px;">💼 Estimated Monthly Financial Protection</div>
                <div style="font-size: 2.2rem; font-weight: 900; color: #10B981; font-family: 'JetBrains Mono', monospace; margin-bottom: 6px;">
                    ${total_savings:,.2f}
                </div>
                <div style="font-size: 0.8rem; color: var(--text-muted); margin-bottom: 16px;">Net capital saved per month at {ensemble_recall:.1%} live benchmark ensemble recall</div>

                <div style="font-size: 0.78rem; color: var(--text-secondary); line-height: 1.8;">
                    <div>• Estimated Unmitigated Fraud Loss: <b style="color:#EF4444; float:right;">${total_baseline_loss:,.2f}</b></div>
                    <div>• Direct Stolen Capital Recovered: <b style="color:var(--primary-cyan); float:right;">+${ai_prevented_fraud_dollars:,.2f}</b></div>
                    <div>• Avoided Bank Chargeback Penalties: <b style="color:#10B981; float:right;">+${ai_prevented_fines:,.2f}</b></div>
                    <hr style="border: 0; border-top: 1px solid var(--border-divider); margin: 8px 0;">
                    <div>• Residual Unprevented Exposure: <b style="color:var(--text-muted); float:right;">${remaining_loss:,.2f}</b></div>
                </div>
            </div>
        """, unsafe_allow_html=True)

    monitor_cutoff = min(0.30, max(0.15, threshold * 0.5))
    critical_cutoff = max(0.85, threshold)
    st.markdown("<h4 style='font-size: 1.05rem; font-weight: 700; margin-top: 10px;'>Automated Rule Enforcement Matrix</h4>", unsafe_allow_html=True)
    st.markdown(f"""
        <div style="display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px;">
            <div class="sentinel-card" style="border-top: 4px solid #10B981;">
                <span class="badge-pill badge-online">✅ CLEAN (&lt; {monitor_cutoff:.2f})</span>
                <h4 style="margin: 10px 0 4px 0;">Frictionless Clearance</h4>
                <div style="font-size: 0.8rem; color:var(--text-muted); line-height: 1.5;">
                    Immediate settlement. Zero customer authentication challenge. Sub-5ms automated clearance.
                </div>
            </div>
            <div class="sentinel-card" style="border-top: 4px solid #3B82F6;">
                <span class="badge-pill badge-info">🔍 MONITOR ({monitor_cutoff:.2f} - {threshold:.2f})</span>
                <h4 style="margin: 10px 0 4px 0;">Passive Telemetry</h4>
                <div style="font-size: 0.8rem; color:var(--text-muted); line-height: 1.5;">
                    Approve with background velocity logging and behavioral anomaly tracking.
                </div>
            </div>
            <div class="sentinel-card" style="border-top: 4px solid #F59E0B;">
                <span class="badge-pill badge-warning">⚠️ HIGH RISK ({threshold:.2f} - {critical_cutoff:.2f})</span>
                <h4 style="margin: 10px 0 4px 0;">Step-Up Verification</h4>
                <div style="font-size: 0.8rem; color:var(--text-muted); line-height: 1.5;">
                    Prompt 3D-Secure 2.0 biometric OTP or push notification approval before payment confirmation.
                </div>
            </div>
            <div class="sentinel-card" style="border-top: 4px solid #EF4444;">
                <span class="badge-pill badge-danger">🚨 CRITICAL (&gt;= {critical_cutoff:.2f})</span>
                <h4 style="margin: 10px 0 4px 0;">Auto-Block & Quarantine</h4>
                <div style="font-size: 0.8rem; color:var(--text-muted); line-height: 1.5;">
                    Decline authorization code. Temporary card freeze. Flag transaction to Security Operations Center.
                </div>
            </div>
        </div>
    """, unsafe_allow_html=True)
