"""Altair and Matplotlib visualization theme builders for fraud & SHAP analytics."""
from typing import Any, Dict, List
import altair as alt
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import shap


def configure_chart_theme(chart: alt.Chart, dark: bool = True) -> alt.Chart:
    """Adapts Altair chart axes, titles, fonts, and gridlines to the active theme."""
    text_color = "#CBD5E1" if dark else "#334155"
    grid_color = "rgba(255, 255, 255, 0.08)" if dark else "rgba(15, 23, 42, 0.08)"
    bg_color = "transparent"

    return chart.configure(
        background=bg_color
    ).configure_view(
        strokeOpacity=0
    ).configure_axis(
        labelColor=text_color,
        titleColor=text_color,
        gridColor=grid_color,
        domainColor=grid_color,
        tickColor=grid_color,
        labelFont="Plus Jakarta Sans",
        titleFont="Plus Jakarta Sans",
        labelFontSize=11,
        titleFontSize=12,
        titleFontWeight=600
    ).configure_legend(
        labelColor=text_color,
        titleColor=text_color,
        labelFont="Plus Jakarta Sans",
        titleFont="Plus Jakarta Sans",
        labelFontSize=11,
        titleFontSize=12,
        titleFontWeight=600
    ).configure_title(
        color=text_color,
        font="Plus Jakarta Sans",
        fontSize=14,
        fontWeight=700,
        anchor="start"
    )


def build_model_comparison_bar(
    model_probs: Dict[str, float],
    is_fraud: bool,
    dark: bool = True
) -> alt.Chart:
    """Creates a comparative bar chart of model predicted fraud probabilities."""
    chart_df = pd.DataFrame({
        "Architecture": list(model_probs.keys()),
        "Fraud Probability": list(model_probs.values()),
    })

    ensemble_color = "#EF4444" if is_fraud else "#10B981"
    color_scale = alt.Scale(
        domain=["1D-CNN", "Bi-LSTM", "Transformer", "XGBoost (Raw)", "Ensemble"],
        range=["#06B6D4", "#6366F1", "#A855F7", "#EC4899", ensemble_color]
    )

    bar_chart = alt.Chart(chart_df).mark_bar(
        cornerRadiusTopLeft=6, cornerRadiusTopRight=6
    ).encode(
        x=alt.X("Architecture:N", title=None, sort=None),
        y=alt.Y("Fraud Probability:Q", title="Probability Score", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("Architecture:N", scale=color_scale, legend=None),
        tooltip=["Architecture:N", alt.Tooltip("Fraud Probability:Q", format=".2%")]
    ).properties(
        title="Individual Model Decision Breakdown",
        height=240
    )

    return configure_chart_theme(bar_chart, dark)


def build_meta_shap_chart(
    contributions: List[Dict[str, Any]],
    dark: bool = True,
) -> alt.Chart:
    """Builds a diverging horizontal bar chart of Stage-2 Meta-Learner SHAP values."""
    df = pd.DataFrame(contributions)
    df["Direction"] = df["shap_impact"].apply(lambda v: "Fraud Risk (+)" if v >= 0 else "Clearance (-)")
    df["Abs Impact"] = df["shap_impact"].abs()

    bars = alt.Chart(df).mark_bar(cornerRadius=5).encode(
        y=alt.Y("model:N", sort=alt.EncodingSortField(field="Abs Impact", order="descending"), title=None),
        x=alt.X("shap_impact:Q", title="SHAP Contribution to Meta-Learner Log-Odds"),
        color=alt.Color(
            "Direction:N",
            scale=alt.Scale(
                domain=["Fraud Risk (+)", "Clearance (-)"],
                range=["#EF4444", "#10B981"],
            ),
            legend=alt.Legend(title=None, orient="top"),
        ),
        tooltip=[
            alt.Tooltip("model:N", title="Base Model"),
            alt.Tooltip("probability:Q", title="Model Prob", format=".2%"),
            alt.Tooltip("shap_impact:Q", title="SHAP Impact", format="+.4f"),
        ],
    )

    zero_rule = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(
        color="#94A3B8" if dark else "#475569",
        strokeDash=[4, 4],
    ).encode(x="x:Q")

    chart = (bars + zero_rule).properties(
        title="Stage 2 Meta-Learner SHAP (Base Model Impact on Ensemble Verdict)",
        height=200,
    )
    return configure_chart_theme(chart, dark)


def build_feature_shap_chart(
    shap_df: pd.DataFrame,
    dark: bool = True,
) -> alt.Chart:
    """Builds a diverging horizontal bar chart of Top-K Stage-1 feature SHAP impacts."""
    bars = alt.Chart(shap_df).mark_bar(cornerRadius=4).encode(
        y=alt.Y("Feature:N", sort=alt.EncodingSortField(field="Abs Impact", order="descending"), title=None),
        x=alt.X("SHAP Impact:Q", title="SHAP Impact (+ pushes toward Fraud, - toward Safe)"),
        color=alt.Color(
            "Direction:N",
            scale=alt.Scale(
                domain=["Fraud Risk (+)", "Clearance (-)"],
                range=["#EF4444", "#10B981"],
            ),
            legend=alt.Legend(title=None, orient="top"),
        ),
        tooltip=[
            alt.Tooltip("Feature:N"),
            alt.Tooltip("Feature Value:Q", format=".4f"),
            alt.Tooltip("SHAP Impact:Q", format="+.4f"),
        ],
    )

    zero_rule = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(
        color="#94A3B8" if dark else "#475569",
        strokeDash=[4, 4],
    ).encode(x="x:Q")

    chart = (bars + zero_rule).properties(
        title="Top Feature Drivers (Stage 1 SHAP Divergence)",
        height=290,
    )
    return configure_chart_theme(chart, dark)


def build_batch_shap_chart(
    batch_shap_df: pd.DataFrame,
    dark: bool = True,
) -> alt.Chart:
    """Builds a global Mean |SHAP| feature importance bar chart for an audited batch."""
    bar_color = "#38BDF8" if dark else "#2563EB"
    chart = alt.Chart(batch_shap_df).mark_bar(
        cornerRadiusTopRight=5, cornerRadiusBottomRight=5, color=bar_color
    ).encode(
        y=alt.Y("Feature:N", sort=alt.EncodingSortField(field="Mean |SHAP|", order="descending"), title=None),
        x=alt.X("Mean |SHAP|:Q", title="Mean Absolute SHAP Impact"),
        tooltip=[
            alt.Tooltip("Feature:N"),
            alt.Tooltip("Mean |SHAP|:Q", format=".4f"),
        ],
    ).properties(
        title="Global Feature Importance Across Batch (Mean |SHAP|)",
        height=320,
    )
    return configure_chart_theme(chart, dark)


def build_shap_waterfall_figure(
    explanation: shap.Explanation,
    max_display: int = 10,
    dark: bool = True,
) -> plt.Figure:
    """Generates a theme-adaptive Matplotlib SHAP Waterfall figure."""
    plot_bg = "#0B0F19" if dark else "#FFFFFF"
    plot_text = "#F1F5F9" if dark else "#0F172A"
    plot_label = "#94A3B8" if dark else "#475569"
    plot_ytick = "#E2E8F0" if dark else "#1E293B"

    fig, ax = plt.subplots(figsize=(9, 4.6), dpi=120)
    fig.patch.set_facecolor(plot_bg)
    ax.set_facecolor(plot_bg)

    with plt.rc_context({
        "text.color": plot_text,
        "axes.labelcolor": plot_label,
        "xtick.color": plot_label,
        "ytick.color": plot_ytick,
        "font.family": "sans-serif",
        "font.size": 8.5,
    }):
        shap.plots.waterfall(explanation, max_display=max_display, show=False)
        plt.title(
            "SHAP Decision Waterfall (f(x) vs Baseline E[f(X)])",
            color=plot_text,
            fontsize=11,
            fontweight="bold",
            pad=12,
        )
        plt.tight_layout()

    return fig
