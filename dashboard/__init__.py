"""
Dashboard page modules.
"""
from .overview import render_overview_page
from .eda_page import render_eda_page
from .churn_page import render_churn_page
from .clv_page import render_clv_page
from .segmentation_page import render_segmentation_page
from .retention_page import render_retention_page
from .model_page import render_model_page

__all__ = [
    "render_overview_page",
    "render_eda_page",
    "render_churn_page",
    "render_clv_page",
    "render_segmentation_page",
    "render_retention_page",
    "render_model_page",
]