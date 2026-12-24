"""Shared presentation for CommerceIQ. Chart data and page controls stay with each page."""
from pathlib import Path

import streamlit as st


NAVIGATION = {
    "Executive Overview": "dashboard",
    "Sales Analytics": "monitoring",
    "Customer Intelligence": "groups",
    "Demand Forecasting": "query_stats",
    "Delivery Risk Prediction": "local_shipping",
    "Customer Sentiment Analysis": "reviews",
    "Model Performance & Evaluation": "analytics",
    "AI Business Insights": "auto_awesome",
}


def add_styles():
    st.html(Path(__file__).with_name("workspace.css"))


def render_sidebar():
    with st.sidebar:
        st.html("""
        <div class="brand-mark">
          <div class="brand-icon" aria-hidden="true"><i></i><i></i><i></i></div>
          <div><div class="brand-name">Commerce<span>IQ</span></div>
          <div class="brand-subtitle">Predictive intelligence</div></div>
        </div>
        <div class="nav-label">Workspace</div>
        """)
        return st.radio(
            "Application navigation",
            list(NAVIGATION),
            format_func=lambda page: f":material/{NAVIGATION[page]}: {page}",
            key="workspace_page",
            label_visibility="collapsed",
        )


def show_chart(fig, *, target=st, **kwargs):
    """Respect page-specific axes, legends, annotations and semantic series colors."""
    fig.update_layout(
        autosize=True,
        font_family="Segoe UI, Arial, sans-serif",
        font_color="#344760",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        hoverlabel=dict(bgcolor="#112540", font_color="#FFFFFF", bordercolor="#112540"),
        legend_font=dict(size=11, color="#435771"),
        bargap=0.28,
    )
    fig.update_xaxes(automargin=True, gridcolor="#E8EEF5", tickfont_size=11)
    fig.update_yaxes(automargin=True, gridcolor="#E8EEF5", tickfont_size=11)
    fig.update_traces(marker_line_width=0, selector=dict(type="bar"))
    fig.update_traces(marker_line=dict(width=2, color="#FFFFFF"), selector=dict(type="pie"))
    target.plotly_chart(fig, **kwargs)
