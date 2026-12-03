"""UI styling, components, and charting modules."""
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

__all__ = [
    "get_full_css",
    "configure_chart_theme",
    "build_model_comparison_bar",
    "build_meta_shap_chart",
    "build_feature_shap_chart",
    "build_batch_shap_chart",
    "build_shap_waterfall_figure",
    "render_hero_banner",
    "render_kpi_cards",
    "render_confusion_pills",
    "render_verdict_card",
    "render_model_score_pills",
    "render_meta_shap_contributions",
    "render_shap_drivers",
]
