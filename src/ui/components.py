"""Modular HTML/UI renderers for Streamlit frontend."""
from typing import Any, Dict, List, Tuple
import streamlit as st


def render_hero_banner(theme_label: str, threshold: float):
    """Renders the top executive hero telemetry banner."""
    st.markdown(f"""
    <div class="hero-container">
        <div>
            <div style="display: flex; align-items: center; gap: 8px; margin-bottom: 6px;">
                <span class="badge-pill badge-online"><span class="pulse-dot"></span> Sentinel Online</span>
                <span class="badge-pill badge-neural">4-Tier Hybrid Ensemble</span>
                <span class="badge-pill badge-cyan">Stacking v2.4</span>
            </div>
            <h1 class="hero-title">AI Credit Card Fraud Detection Using Hybrid Ensemble Model</h1>
            <div class="hero-subtitle">
                Autonomous real-time fraud mitigation powered by 1D-CNN + Bi-LSTM + Transformer + XGBoost Meta-Learner.
            </div>
        </div>
        <div style="display: flex; gap: 12px; align-items: center;">
            <div class="hero-stat-box">
                <div style="font-size: 0.72rem; color: var(--text-muted); font-weight: 600; text-transform: uppercase;">Active Theme</div>
                <div style="font-size: 0.95rem; font-weight: 700; color: var(--text-primary); margin-top: 2px;">{theme_label}</div>
            </div>
            <div class="hero-stat-box">
                <div style="font-size: 0.72rem; color: var(--text-muted); font-weight: 600; text-transform: uppercase;">Active Threshold</div>
                <div style="font-size: 1.4rem; font-weight: 800; color: var(--primary-cyan); font-family: 'JetBrains Mono', monospace;">{threshold:.2f}</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_kpi_cards(
    n_total: int,
    infer_duration_ms: float,
    n_flagged: int,
    flag_rate: float,
    threshold: float,
    flagged_volume: float,
    total_volume: float,
    consensus_agreed: float,
):
    """Renders the 4 high-level batch audit KPI telemetry cards."""
    avg_ms = infer_duration_ms / max(n_total, 1)
    st.markdown(f"""
        <div class="kpi-container">
            <div class="kpi-card">
                <div class="kpi-label">💳 Audited Payload</div>
                <div class="kpi-value">{n_total:,}</div>
                <div class="kpi-subtext">Latency: {infer_duration_ms:.1f}ms (~{avg_ms:.2f}ms / row)</div>
            </div>
            <div class="kpi-card danger">
                <div class="kpi-label">🚨 Fraud Quarantine</div>
                <div class="kpi-value" style="color: #EF4444;">{n_flagged:,} <span style="font-size: 1rem; color: var(--text-muted);">({flag_rate:.1%})</span></div>
                <div class="kpi-subtext">Transactions >= {threshold:.2f} probability</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">💰 Protected Capital</div>
                <div class="kpi-value" style="color: var(--primary-cyan);">${flagged_volume:,.2f}</div>
                <div class="kpi-subtext">Total volume screened: ${total_volume:,.2f}</div>
            </div>
            <div class="kpi-card success">
                <div class="kpi-label">🤝 Multi-Model Consensus</div>
                <div class="kpi-value" style="color: #10B981;">{consensus_agreed:.1%}</div>
                <div class="kpi-subtext">Concordance across 4 base learners</div>
            </div>
        </div>
    """, unsafe_allow_html=True)


def render_confusion_pills(tp: int, fp: int, fn: int, tn: int):
    """Renders the 4 confusion matrix outcome summary cards."""
    st.markdown(f"""
        <div style="display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-top: 12px;">
            <div class="model-pill-score" style="border-left: 3px solid #10B981;">
                <div style="font-size: 0.72rem; color: var(--text-muted); font-weight: 600;">TRUE POSITIVES (CAUGHT)</div>
                <div class="model-pill-val" style="color: #10B981;">{tp:,}</div>
            </div>
            <div class="model-pill-score" style="border-left: 3px solid #F59E0B;">
                <div style="font-size: 0.72rem; color: var(--text-muted); font-weight: 600;">FALSE POSITIVES (FALSE ALARM)</div>
                <div class="model-pill-val" style="color: #F59E0B;">{fp:,}</div>
            </div>
            <div class="model-pill-score" style="border-left: 3px solid #EF4444;">
                <div style="font-size: 0.72rem; color: var(--text-muted); font-weight: 600;">FALSE NEGATIVES (MISSED)</div>
                <div class="model-pill-val" style="color: #EF4444;">{fn:,}</div>
            </div>
            <div class="model-pill-score" style="border-left: 3px solid var(--primary-cyan);">
                <div style="font-size: 0.72rem; color: var(--text-muted); font-weight: 600;">TRUE NEGATIVES (CLEAN)</div>
                <div class="model-pill-val" style="color: var(--primary-cyan);">{tn:,}</div>
            </div>
        </div>
    """, unsafe_allow_html=True)


def render_verdict_card(is_fraud: bool, ens_prob: float):
    """Renders the primary real-time transaction authorization verdict."""
    if is_fraud:
        verdict_html = f"""
            <div class="verdict-fraud">
                <div style="display: flex; justify-content: space-between; align-items: flex-start;">
                    <div>
                        <span class="badge-pill badge-danger"><span class="pulse-dot" style="background:#EF4444;"></span> HIGH RISK CRITICAL</span>
                        <h2 class="verdict-fraud-title">🚨 TRANSACTION FLAGGED AS FRAUD</h2>
                        <div class="verdict-fraud-sub">Autonomous Action: <b>CARD ACCESS FROZEN • 2FA STEP-UP CHALLENGE</b></div>
                    </div>
                    <div style="text-align: right;">
                        <div style="font-size: 0.75rem; color: var(--text-muted); text-transform: uppercase;">Confidence Score</div>
                        <div style="font-size: 2.3rem; font-weight: 900; color: #EF4444; font-family: 'JetBrains Mono', monospace;">{ens_prob:.1%}</div>
                    </div>
                </div>
            </div>
        """
    else:
        verdict_html = f"""
            <div class="verdict-safe">
                <div style="display: flex; justify-content: space-between; align-items: flex-start;">
                    <div>
                        <span class="badge-pill badge-online"><span class="pulse-dot"></span> CLEAN TRANSACTION</span>
                        <h2 class="verdict-safe-title">✅ TRANSACTION AUTHORIZED</h2>
                        <div class="verdict-safe-sub">Autonomous Action: <b>INSTANT ZERO-FRICTION COMMERCE APPROVAL</b></div>
                    </div>
                    <div style="text-align: right;">
                        <div style="font-size: 0.75rem; color: var(--text-muted); text-transform: uppercase;">Fraud Likelihood</div>
                        <div style="font-size: 2.3rem; font-weight: 900; color: #10B981; font-family: 'JetBrains Mono', monospace;">{ens_prob:.1%}</div>
                    </div>
                </div>
            </div>
        """
    st.markdown(verdict_html, unsafe_allow_html=True)


def render_model_score_pills(models_meta: List[Tuple[str, float, str, str]]):
    """Renders 4-column base learner discordance cards."""
    cols = st.columns(len(models_meta))
    for idx, (name, prob, role, color) in enumerate(models_meta):
        with cols[idx]:
            st.markdown(f"""
                <div class="model-pill-score">
                    <div style="font-size: 0.74rem; font-weight: 700; color: {color}; text-transform: uppercase;">{name}</div>
                    <div class="model-pill-val">{prob:.1%}</div>
                    <div style="font-size: 0.70rem; color: var(--text-dim);">{role}</div>
                </div>
            """, unsafe_allow_html=True)


def render_meta_shap_contributions(contributions: List[Dict[str, Any]], is_dark: bool = True):
    """Renders exact SHAP attributions of each base learner to the Stacking Meta-Learner."""
    st.markdown(
        "<div style='font-size: 0.82rem; font-weight: 700; color: var(--primary-cyan); margin-bottom: 8px;'>"
        "🧠 STACKING META-LEARNER ATTRIBUTION (SHAP per Base Model)</div>",
        unsafe_allow_html=True,
    )
    cols = st.columns(len(contributions))
    for idx, item in enumerate(contributions):
        impact = item["shap_impact"]
        is_pos = impact >= 0
        accent = "#EF4444" if is_pos else "#10B981"
        sign = "+" if is_pos else ""
        bg = ("rgba(239, 68, 68, 0.08)" if is_pos else "rgba(16, 185, 129, 0.08)") if is_dark else (
            "#FEF2F2" if is_pos else "#F0FDF4"
        )
        with cols[idx]:
            st.markdown(f"""
                <div style="background: {bg}; border-left: 3px solid {accent}; border-radius: 8px; padding: 8px 10px; font-size: 0.80rem;">
                    <div style="font-weight: 700; color: var(--text-primary);">{item['model']}</div>
                    <div style="font-family: 'JetBrains Mono', monospace; color: {accent}; font-weight: 700; margin-top: 2px;">
                        {sign}{impact:.3f} SHAP
                    </div>
                    <div style="font-size: 0.70rem; color: var(--text-muted);">p = {item['probability']:.1%}</div>
                </div>
            """, unsafe_allow_html=True)


def render_shap_drivers(
    risk_drivers: List[Dict[str, Any]],
    mitigating_factors: List[Dict[str, Any]],
    is_dark: bool = True
):
    """Renders Explainable AI SHAP top driver cards for raw/engineered transaction features."""
    pos_box_bg = "rgba(239, 68, 68, 0.08)" if is_dark else "#FEF2F2"
    neg_box_bg = "rgba(16, 185, 129, 0.08)" if is_dark else "#F0FDF4"
    val_color = "#CBD5E1" if is_dark else "#334155"

    c_risk, c_mit = st.columns(2)
    with c_risk:
        st.markdown("<div style='font-size: 0.82rem; font-weight: 700; color: #EF4444; margin-bottom: 8px;'>🚨 TOP FRAUD RISK DRIVERS (+SHAP, XGBoost Base)</div>", unsafe_allow_html=True)
        if risk_drivers:
            for item in risk_drivers:
                st.markdown(f"""
                    <div style="background: {pos_box_bg}; border-left: 3px solid #EF4444; border-radius: 8px; padding: 8px 12px; margin-bottom: 6px; display: flex; justify-content: space-between; font-size: 0.82rem;">
                        <span><b>{item['feature']}</b> = <span style="font-family: 'JetBrains Mono', monospace; color:{val_color};">{item['raw_value']:.3f}</span></span>
                        <span style="color: #EF4444; font-weight: 700; font-family: 'JetBrains Mono', monospace;">+{item['shap_impact']:.3f} SHAP</span>
                    </div>
                """, unsafe_allow_html=True)
        else:
            st.caption("No positive fraud risk drivers for this transaction.")

    with c_mit:
        st.markdown("<div style='font-size: 0.82rem; font-weight: 700; color: #10B981; margin-bottom: 8px;'>🛡️ TOP CLEARANCE FACTORS (-SHAP, XGBoost Base)</div>", unsafe_allow_html=True)
        if mitigating_factors:
            for item in mitigating_factors:
                st.markdown(f"""
                    <div style="background: {neg_box_bg}; border-left: 3px solid #10B981; border-radius: 8px; padding: 8px 12px; margin-bottom: 6px; display: flex; justify-content: space-between; font-size: 0.82rem;">
                        <span><b>{item['feature']}</b> = <span style="font-family: 'JetBrains Mono', monospace; color:{val_color};">{item['raw_value']:.3f}</span></span>
                        <span style="color: #10B981; font-weight: 700; font-family: 'JetBrains Mono', monospace;">{item['shap_impact']:.3f} SHAP</span>
                    </div>
                """, unsafe_allow_html=True)
        else:
            st.caption("No mitigating clearance factors for this transaction.")
