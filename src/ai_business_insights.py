"""AI Business Insights page for the CommerceIQ Streamlit application."""

from html import escape
from typing import Any, Dict, List, Optional

import pandas as pd
import plotly.express as px
import streamlit as st

from src.workspace import show_chart
from src.customer_sentiment import REVIEW_FILES
from src.data_loader import DATA_FILES, file_version, project_root

from src.ai_engine import (
    AnalyticsAnswer,
    answer_business_question,
    build_analytics_snapshot,
    build_dynamic_insights,
    generate_qualitative_context,
    groq_configuration,
)


NAVY = "#101D35"
BLUE = "#2563EB"
CYAN = "#0891A8"
GRID = "#E8EDF4"
SUGGESTED_QUESTIONS = (
    "What is our total revenue?",
    "Which product categories generate the highest sales?",
    "Which states have the highest delivery delays?",
    "What is our repeat customer rate?",
    "Which customer segments need attention?",
    "What is the expected demand for the next 12 weeks?",
    "What are the major customer complaints?",
    "Which delivery risk model performs best?",
    "How can we improve business performance?",
)


def _get_snapshot(data: Dict[str, pd.DataFrame]) -> Dict[str, Dict[str, Any]]:
    root = project_root()
    version = tuple(file_version(root / path) for path in (*DATA_FILES.values(), *REVIEW_FILES))
    if st.session_state.get("ai_snapshot_version") != version or "ai_analytics_snapshot" not in st.session_state:
        with st.spinner("Preparing verified business analytics..."):
            st.session_state["ai_analytics_snapshot"] = build_analytics_snapshot(data)
            st.session_state["ai_snapshot_version"] = version
    return st.session_state["ai_analytics_snapshot"]


def _render_kpis(snapshot: Dict[str, Dict[str, Any]]) -> None:
    sales = snapshot.get("sales", {})
    customers = snapshot.get("customers", {})
    demand = snapshot.get("demand", {})
    sentiment = snapshot.get("sentiment", {})
    values = [
        (
            "Historical product sales",
            f"R$ {sales['product_sales']:,.0f}" if sales.get("available") and sales.get("product_sales") is not None else "Unavailable",
            "Order-level product sales; freight excluded",
        ),
        (
            "Repeat customer rate",
            f"{customers['repeat_rate']:.1%}" if customers.get("available") and customers.get("repeat_rate") is not None else "Unavailable",
            "Distinct customers with multiple distinct orders",
        ),
        (
            "Saved 12-week forecast",
            f"{demand['forecast_total']:,.0f}" if demand.get("available") else "Unavailable",
            "Forecasted items; not observed demand",
        ),
        (
            "Negative review share",
            f"{sentiment['negative_pct']:.1%}" if sentiment.get("available") and sentiment.get("negative_pct") is not None else "Unavailable",
            "Of reviews with saved sentiment labels",
        ),
    ]
    columns = st.columns(4)
    for column, (label, value, caption) in zip(columns, values):
        with column:
            st.markdown(
                f"""
                <div class="kpi-card">
                  <div class="kpi-label">{escape(label)}</div>
                  <div class="kpi-value">{escape(value)}</div>
                  <div class="kpi-caption">{escape(caption)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _insight_cards(insights: List[Dict[str, str]]) -> None:
    for offset in range(0, len(insights), 3):
        row = st.columns(3)
        for column, insight in zip(row, insights[offset : offset + 3]):
            with column:
                st.markdown(
                    f"""
                    <div class="ai-insight-card">
                      <div class="ai-insight-title">{escape(insight['title'])}</div>
                      <div class="ai-insight-body">{escape(insight['body'])}</div>
                      <div class="ai-insight-source">{escape(insight['source'])}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


def _answer_figure(answer: AnalyticsAnswer):
    data = answer.chart_data
    if data is None or data.empty:
        return None

    if answer.intent == "sales":
        fig = px.line(data, x="Period", y="Product sales", markers=True)
    elif answer.intent in ("categories", "recommendations"):
        data = data.sort_values("Product sales", ascending=True)
        fig = px.bar(data, x="Product sales", y="Category", orientation="h")
    elif answer.intent == "sellers":
        data = data.sort_values("Product sales", ascending=True)
        fig = px.bar(data, x="Product sales", y="Seller location", orientation="h")
    elif answer.intent == "repeat":
        fig = px.bar(data, x="Orders per customer", y="Customers")
    elif answer.intent == "segments":
        data = data.sort_values("Customers", ascending=True)
        hover = [
            column
            for column in ("Average_Recency", "Average_Frequency", "Average_Monetary")
            if column in data.columns
        ]
        fig = px.bar(data, x="Customers", y="Segment", orientation="h", hover_data=hover)
    elif answer.intent == "delivery_states":
        data = data.sort_values("Late delivery rate", ascending=True)
        fig = px.bar(
            data,
            x="Late delivery rate",
            y="State",
            orientation="h",
            hover_data=[column for column in ("late_orders", "orders") if column in data.columns],
        )
        fig.update_xaxes(tickformat=".0%")
    elif answer.intent == "demand":
        fig = px.line(data, x="Week", y="Forecast items", markers=True)
    elif answer.intent == "sentiment":
        data = data.sort_values("Negative reviews", ascending=True)
        fig = px.bar(data, x="Negative reviews", y="Keyword", orientation="h")
    elif answer.intent == "delivery_model":
        fig = px.bar(
            data,
            x="Average Precision",
            y="Model name",
            orientation="h",
            hover_data=[column for column in ("ROC-AUC",) if column in data.columns],
        )
    else:
        return None

    if answer.intent in ("sales", "demand"):
        fig.update_traces(line=dict(color=BLUE, width=3), marker=dict(color=CYAN, size=7))
    else:
        fig.update_traces(marker_color=BLUE)
    fig.update_layout(
        template="plotly_white",
        height=330,
        margin=dict(l=12, r=16, t=16, b=12),
        font=dict(family="Inter, Segoe UI, sans-serif", color=NAVY, size=12),
        showlegend=False,
        xaxis=dict(showgrid=True, gridcolor=GRID, zeroline=False),
        yaxis=dict(showgrid=False, automargin=True),
    )
    return fig


def _render_answer(
    answer: AnalyticsAnswer,
    context: Optional[str],
    provider_status: str,
    chart_key: str,
) -> None:
    st.caption("CommerceIQ  ·  Local analytics")
    st.markdown(answer.response)
    if context:
        st.info(f"**AI commentary**\n\n{context}", icon=":material/auto_awesome:")
    st.caption(provider_status)

    figure = _answer_figure(answer)
    if figure is not None:
        show_chart(figure, width="stretch", key=chart_key)
    elif answer.chart_data is not None and not answer.chart_data.empty:
        st.dataframe(answer.chart_data, hide_index=True, width="stretch")

    with st.expander("Sources, time period, metric definition and limitations"):
        st.markdown(f"**Sources:** {', '.join(answer.sources) if answer.sources else 'Unavailable'}")
        st.markdown(f"**Period:** {answer.period}")
        st.markdown(f"**Metric definition:** {answer.definition}")
        st.markdown(f"**Limitations:** {answer.limitations}")


def _process_question(question: str, snapshot: Dict[str, Dict[str, Any]]) -> None:
    st.session_state["ai_chat_history"].append({"role": "user", "content": question})
    try:
        answer = answer_business_question(question, snapshot)
    except ValueError as exc:
        st.session_state["ai_chat_history"].append(
            {
                "role": "assistant",
                "content": f"I could not process that question: {exc}",
                "context": None,
                "provider_status": "Local validation prevented an unsupported request.",
                "answer": None,
            }
        )
        return

    if answer is None:
        response = (
            "I can answer questions about historical sales, product categories and sellers, "
            "repeat purchases and RFM segments, delivery delays, saved demand forecasts, "
            "saved customer sentiment, and documented delivery-model evaluation. "
            "I do not execute arbitrary code or SQL."
        )
        st.session_state["ai_chat_history"].append(
            {
                "role": "assistant",
                "content": response,
                "context": None,
                "provider_status": "Unsupported topic handled by the local rules.",
                "answer": None,
            }
        )
        return

    try:
        context, provider_status = generate_qualitative_context(answer)
    except ValueError:
        context = None
        provider_status = "Groq configuration is invalid; the local verified analytics answer is shown."
    st.session_state["ai_chat_history"].append(
        {
            "role": "assistant",
            "content": answer.response,
            "context": context,
            "provider_status": provider_status,
            "answer": answer,
        }
    )


def _submit_question(question: str, snapshot: Dict[str, Dict[str, Any]]) -> None:
    with st.spinner("Calculating a verified answer from project analytics..."):
        _process_question(question, snapshot)


def _history_download(history: List[Dict[str, Any]]) -> str:
    lines = ["CommerceIQ — AI Business Insights", ""]
    for item in history:
        if item["role"] == "user":
            lines.extend(("You:", item["content"], ""))
            continue
        lines.extend(("CommerceIQ:", item["content"]))
        answer = item.get("answer")
        if answer is not None:
            lines.extend(
                (
                    f"Sources: {', '.join(answer.sources) if answer.sources else 'Unavailable'}",
                    f"Period: {answer.period}",
                    f"Definition: {answer.definition}",
                    f"Limitations: {answer.limitations}",
                )
            )
        if item.get("context"):
            lines.append(f"Qualitative context: {item['context']}")
        lines.append("")
    return "\n".join(lines)


def render_ai_business_insights(data: Dict[str, pd.DataFrame]) -> None:
    st.markdown('<div class="page-eyebrow">CommerceIQ · Decision Support</div>', unsafe_allow_html=True)
    st.markdown('<h1 class="page-title">AI Business Insights</h1>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-subtitle">Explore verified business metrics, historical patterns and carefully bounded recommendations.</div>',
        unsafe_allow_html=True,
    )
    try:
        api_key, model = groq_configuration()
        if api_key:
            status = f"Optional Groq context enabled · {model}. Only numeric aggregates and fixed metric definitions are sent."
        else:
            status = "Local analytics mode · no Groq credentials configured. No external request will be made."
    except ValueError:
        status = "Local analytics mode · Groq configuration is invalid; verified local answers remain available."
    st.markdown(f'<div class="ai-status">{escape(status)}</div>', unsafe_allow_html=True)

    snapshot = _get_snapshot(data)
    with st.expander("Business snapshot and automated insights"):
        _render_kpis(snapshot)
        st.markdown('<div class="section-title">Automated business insights</div>', unsafe_allow_html=True)
        _insight_cards(build_dynamic_insights(snapshot))
        st.caption(
            "Historical observations, saved forecasts and model evaluation are labeled separately. "
            "Recommendations are review priorities, not causal findings or guaranteed outcomes."
        )

    heading, actions = st.columns([3, 1], vertical_alignment="center")
    with heading:
        st.markdown('<div class="section-title">CommerceIQ Assistant</div>', unsafe_allow_html=True)
    with actions:
        if st.button("Clear chat", key="ai-clear-chat", use_container_width=True):
            st.session_state["ai_chat_history"] = []
            st.rerun()

    if "ai_chat_history" not in st.session_state:
        st.session_state["ai_chat_history"] = []

    if not st.session_state["ai_chat_history"]:
        st.markdown(
            '<div class="ai-hero"><strong>What would you like to explore?</strong>'
            '<p>Ask about your business in plain language. CommerceIQ calculates metrics locally '
            'and displays optional AI commentary separately.</p></div>',
            unsafe_allow_html=True,
        )
        for start in range(0, len(SUGGESTED_QUESTIONS), 3):
            columns = st.columns(3)
            for column, question in zip(columns, SUGGESTED_QUESTIONS[start : start + 3]):
                with column:
                    if st.button(
                        question,
                        key=f"ai-suggested-{start}-{question}",
                        use_container_width=True,
                    ):
                        _submit_question(question, snapshot)
                        st.rerun()
    else:
        for index, item in enumerate(st.session_state["ai_chat_history"]):
            avatar = ":material/person:" if item["role"] == "user" else ":material/auto_awesome:"
            with st.chat_message(item["role"], avatar=avatar):
                if item["role"] == "user":
                    st.text(item["content"])
                elif item.get("answer") is not None:
                    _render_answer(
                        item["answer"],
                        item.get("context"),
                        item["provider_status"],
                        f"ai-chart-{index}-{item['answer'].intent}",
                    )
                else:
                    st.markdown(item["content"])
                    st.caption(item.get("provider_status", ""))

    if st.session_state["ai_chat_history"]:
        last_assistant = next(
            (
                item.get("answer")
                for item in reversed(st.session_state["ai_chat_history"])
                if item["role"] == "assistant" and item.get("answer") is not None
            ),
            None,
        )
        if last_assistant and last_assistant.followups:
            st.markdown("**Suggested follow-ups**")
            columns = st.columns(min(3, len(last_assistant.followups)))
            for index, (column, question) in enumerate(zip(columns, last_assistant.followups)):
                with column:
                    if st.button(
                        question,
                        key=f"ai-followup-{index}",
                        use_container_width=True,
                    ):
                        _submit_question(question, snapshot)
                        st.rerun()

        st.download_button(
            "Download conversation summary",
            data=_history_download(st.session_state["ai_chat_history"]),
            file_name="commerceiq_business_insights.txt",
            mime="text/plain",
            key="ai-download-summary",
        )

    prompt = st.chat_input(
        "Ask CommerceIQ about your data…",
        max_chars=1000,
        key="ai-chat-input",
    )
    if prompt:
        _submit_question(prompt, snapshot)
        st.rerun()
