"""Altair and visualization theme builders for fraud analytics."""
from typing import Dict
import altair as alt
import pandas as pd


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
