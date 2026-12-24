"""Customer review sentiment analytics using existing CommerceIQ outputs."""

from datetime import date
from pathlib import Path
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.workspace import show_chart

from src.data_loader import file_version, project_root
from src.sentiment_engine import (
    MAX_REVIEW_CHARACTERS,
    MODEL_ID,
    MODEL_MAX_TOKENS,
    TESTED_TORCH_VERSION,
    TESTED_TRANSFORMERS_VERSION,
    SentimentInferenceError,
    SentimentInputError,
    SentimentModelError,
    SentimentResult,
    predict_sentiment,
)


NAVY = "#101D35"
BLUE = "#2563EB"
CYAN = "#0891A8"
GREEN = "#078466"
AMBER = "#CF7909"
RED = "#D13D56"
MUTED = "#64748B"
GRID = "#E8EDF4"
SENTIMENT_ORDER = ["positive", "neutral", "negative"]
SENTIMENT_COLORS = {
    "positive": GREEN,
    "neutral": AMBER,
    "negative": RED,
}

REVIEW_COLUMNS = {
    "review_id",
    "order_id",
    "review_score",
    "review_comment_title",
    "review_comment_message",
    "review_creation_date",
    "review_answer_timestamp",
}
PREDICTION_COLUMNS = {
    "review_id",
    "order_id",
    "sentiment",
    "sentiment_confidence",
    "rating_sentiment",
    "sentiment_agreement",
}
EXPLORER_COLUMNS = (
    "review_creation_date",
    "review_score",
    "sentiment",
    "sentiment_confidence",
    "sentiment_agreement",
    "review_comment_title",
    "review_comment_message",
)


REVIEW_FILES = (
    "data/cleaned/order_reviews_cleaned.csv",
    "data/processed/sentiment_summary.csv",
    "data/processed/negative_review_keywords.csv",
)


def load_clean_reviews() -> pd.DataFrame:
    return _read_reviews(file_version(project_root() / REVIEW_FILES[0]))


@st.cache_data(show_spinner="Loading original customer reviews...", max_entries=1)
def _read_reviews(version: tuple) -> pd.DataFrame:
    """Load cleaned review records, including rows without classifier output."""
    path = Path(version[0])
    if not path.is_file():
        raise FileNotFoundError(f"Cleaned review source was not found: {path.name}")
    frame = pd.read_csv(path, low_memory=False)
    missing = REVIEW_COLUMNS.difference(frame.columns)
    if missing:
        raise ValueError(f"{path.name} is missing columns: {', '.join(sorted(missing))}")
    return frame


def load_sentiment_references() -> Tuple[pd.DataFrame, pd.DataFrame]:
    return _read_references(tuple(file_version(project_root() / name) for name in REVIEW_FILES[1:]))


@st.cache_data(show_spinner=False, max_entries=1)
def _read_references(versions: tuple) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load persisted sentiment summary and negative keyword reference outputs."""
    summary_path, keywords_path = (Path(entry[0]) for entry in versions)
    if not summary_path.is_file():
        raise FileNotFoundError(f"Sentiment summary was not found: {summary_path.name}")
    if not keywords_path.is_file():
        raise FileNotFoundError(f"Negative-review keyword output was not found: {keywords_path.name}")

    summary = pd.read_csv(summary_path, low_memory=False)
    keywords = pd.read_csv(keywords_path, low_memory=False)
    missing_summary = {"Sentiment", "Review_Count", "Percentage"}.difference(summary.columns)
    missing_keywords = {"Keyword", "Score"}.difference(keywords.columns)
    if missing_summary:
        raise ValueError(
            f"{summary_path.name} is missing columns: {', '.join(sorted(missing_summary))}"
        )
    if missing_keywords:
        raise ValueError(
            f"{keywords_path.name} is missing columns: {', '.join(sorted(missing_keywords))}"
        )
    summary["Review_Count"] = pd.to_numeric(summary["Review_Count"], errors="coerce")
    summary["Percentage"] = pd.to_numeric(summary["Percentage"], errors="coerce")
    keywords["Score"] = pd.to_numeric(keywords["Score"], errors="coerce")
    return summary, keywords


def _written_comment(frame: pd.DataFrame) -> pd.Series:
    """True when either original review text field contains non-whitespace text."""
    written = pd.Series(False, index=frame.index)
    for column in ("review_comment_title", "review_comment_message"):
        text = frame[column].fillna("").astype(str).str.strip()
        written |= text.ne("") & text.str.lower().ne("nan")
    return written


def prepare_review_data(
    raw_reviews: pd.DataFrame,
    predictions: pd.DataFrame,
    orders: pd.DataFrame,
    product_sales: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, int]:
    """Create one row per review and a distinct review/order/category context table."""
    missing_reviews = REVIEW_COLUMNS.difference(raw_reviews.columns)
    missing_predictions = PREDICTION_COLUMNS.difference(predictions.columns)
    required_order_columns = {
        "order_id",
        "customer_state",
        "order_status",
        "delivery_status",
    }
    missing_orders = required_order_columns.difference(orders.columns)
    if missing_reviews or missing_predictions or missing_orders:
        missing = sorted(missing_reviews | missing_predictions | missing_orders)
        raise ValueError("Sentiment sources are missing required columns: " + ", ".join(missing))
    if not {"order_id", "product_category_name_english"}.issubset(product_sales.columns):
        raise ValueError("Product data is missing order_id or product category.")

    raw = raw_reviews.copy()
    raw["review_creation_date"] = pd.to_datetime(raw["review_creation_date"], errors="coerce")
    raw["review_score"] = pd.to_numeric(raw["review_score"], errors="coerce")
    raw = raw.dropna(subset=["review_id"])

    # Each review ID may reference multiple order IDs; review-level attributes
    # are identical in the prepared source, so retain one original review row.
    raw_unique = raw.drop_duplicates("review_id", keep="first").copy()
    raw_unique["has_written_comment"] = _written_comment(raw_unique)

    scores = predictions.copy().dropna(subset=["review_id"])
    scores["sentiment"] = scores["sentiment"].astype("string").str.strip().str.lower()
    scores["sentiment_confidence"] = pd.to_numeric(
        scores["sentiment_confidence"], errors="coerce"
    )
    # The sentiment export has duplicate IDs linked to multiple orders. Keep
    # the first saved inference record once per review, never count it as new.
    scores_unique = scores.drop_duplicates("review_id", keep="first").copy()
    sentiment_fields = [
        "review_id",
        "sentiment",
        "sentiment_confidence",
        "rating_sentiment",
        "sentiment_agreement",
    ]
    review_data = raw_unique.merge(
        scores_unique[sentiment_fields],
        on="review_id",
        how="left",
        validate="one_to_one",
    )

    review_orders = raw[["review_id", "order_id"]].drop_duplicates(
        ["review_id", "order_id"]
    )
    order_context_columns = [
        "order_id",
        "customer_state",
        "order_status",
        "delivery_status",
    ]
    order_context = orders[order_context_columns].drop_duplicates("order_id")
    if order_context["order_id"].duplicated().any():
        raise ValueError("Order context is not unique by order_id.")
    review_context = review_orders.merge(
        order_context,
        on="order_id",
        how="left",
        validate="many_to_one",
    )

    category_map = product_sales[
        ["order_id", "product_category_name_english"]
    ].drop_duplicates(["order_id", "product_category_name_english"])
    review_context = review_context.merge(
        category_map,
        on="order_id",
        how="left",
        validate="many_to_many",
    )
    review_context = review_context.merge(
        review_data[
            [
                "review_id",
                "review_creation_date",
                "review_score",
                "sentiment",
                "sentiment_confidence",
                "sentiment_agreement",
            ]
        ],
        on="review_id",
        how="left",
        validate="many_to_one",
    )
    duplicate_prediction_rows = int(
        len(predictions.dropna(subset=["review_id"]))
        - predictions["review_id"].dropna().nunique()
    )
    return review_data, review_context, duplicate_prediction_rows


def filter_review_data(
    reviews: pd.DataFrame,
    context: pd.DataFrame,
    start_date: date,
    end_date: date,
    state: str,
    category: str,
    rating: str,
    sentiment: str,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Filter review IDs through their order-level/category associations."""
    pairs = context.copy()
    review_dates = pd.to_datetime(pairs["review_creation_date"], errors="coerce")
    mask = (
        review_dates.notna()
        & review_dates.dt.date.ge(start_date)
        & review_dates.dt.date.le(end_date)
    )
    if state == "(Missing state)":
        mask &= pairs["customer_state"].isna()
    elif state != "All states":
        mask &= pairs["customer_state"].astype("string").eq(state).fillna(False)
    if category == "(No mapped category)":
        mask &= pairs["product_category_name_english"].isna()
    elif category != "All categories":
        mask &= pairs["product_category_name_english"].astype("string").eq(category).fillna(False)
    if rating == "(Missing rating)":
        mask &= pairs["review_score"].isna()
    elif rating != "All ratings":
        mask &= pairs["review_score"].eq(int(rating))
    if sentiment == "(Unclassified)":
        mask &= pairs["sentiment"].isna()
    elif sentiment != "All sentiments":
        mask &= pairs["sentiment"].eq(sentiment)

    filtered_context = pairs.loc[mask].copy()
    selected_ids = filtered_context["review_id"].dropna().unique()
    filtered_reviews = reviews.loc[reviews["review_id"].astype(object).isin(selected_ids)].copy()
    return filtered_reviews, filtered_context


def _kpis(reviews: pd.DataFrame) -> Dict[str, Optional[float]]:
    classified = reviews.loc[reviews["sentiment"].isin(SENTIMENT_ORDER)]
    sentiment_counts = classified["review_id"].nunique()
    counts = classified.groupby("sentiment")["review_id"].nunique()
    agreements = reviews.loc[reviews["sentiment_agreement"].notna(), "sentiment_agreement"]
    return {
        "total_reviews": int(reviews["review_id"].nunique()),
        "written_comments": int(reviews.loc[reviews["has_written_comment"], "review_id"].nunique()),
        "average_rating": float(reviews["review_score"].mean())
        if reviews["review_score"].notna().any()
        else None,
        "positive_pct": float(counts.get("positive", 0) / sentiment_counts)
        if sentiment_counts
        else None,
        "neutral_pct": float(counts.get("neutral", 0) / sentiment_counts)
        if sentiment_counts
        else None,
        "negative_pct": float(counts.get("negative", 0) / sentiment_counts)
        if sentiment_counts
        else None,
        "agreement_pct": float(agreements.astype(bool).mean()) if not agreements.empty else None,
        "negative_reviews": int(counts.get("negative", 0)),
        "classified_reviews": int(sentiment_counts),
    }


def _filters(context: pd.DataFrame) -> Tuple[date, date, str, str, str, str, str]:
    valid_dates = pd.to_datetime(context["review_creation_date"], errors="coerce").dropna()
    if valid_dates.empty:
        raise ValueError("Review history has no valid review dates for filtering.")
    min_date, max_date = valid_dates.min().date(), valid_dates.max().date()
    states = sorted(context["customer_state"].dropna().astype(str).unique())
    categories = sorted(
        context["product_category_name_english"].dropna().astype(str).unique()
    )
    state_options = ["All states"] + states
    category_options = ["All categories"] + categories
    if context["customer_state"].isna().any():
        state_options.append("(Missing state)")
    if context["product_category_name_english"].isna().any():
        category_options.append("(No mapped category)")
    defaults = {
        "sentiment_date_range": (min_date, max_date),
        "sentiment_state": "All states",
        "sentiment_category": "All categories",
        "sentiment_rating": "All ratings",
        "sentiment_type": "All sentiments",
        "sentiment_search": "",
    }
    with st.sidebar:
        st.markdown(
            '<div class="nav-label">Sentiment filters</div>',
            unsafe_allow_html=True,
        )
        if st.button("Reset Sentiment Filters", width="stretch", key="sentiment_reset"):
            for key, value in defaults.items():
                st.session_state[key] = value
        for key, value in defaults.items():
            st.session_state.setdefault(key, value)
        selected_range = st.date_input(
            "Review date range",
            min_value=min_date,
            max_value=max_date,
            key="sentiment_date_range",
        )
        if isinstance(selected_range, (tuple, list)):
            if not selected_range:
                start_date = end_date = min_date
            elif len(selected_range) == 1:
                start_date = end_date = selected_range[0]
            else:
                start_date, end_date = selected_range
        else:
            start_date = end_date = selected_range
        state = st.selectbox("Customer state", state_options, key="sentiment_state")
        category = st.selectbox(
            "Product category",
            category_options,
            key="sentiment_category",
        )
        rating_options = ["All ratings", "1", "2", "3", "4", "5"]
        if context["review_score"].isna().any():
            rating_options.append("(Missing rating)")
        rating = st.selectbox("Review rating", rating_options, key="sentiment_rating")
        sentiment_options = ["All sentiments"] + SENTIMENT_ORDER
        if context["sentiment"].isna().any():
            sentiment_options.append("(Unclassified)")
        sentiment = st.selectbox(
            "Sentiment type",
            sentiment_options,
            key="sentiment_type",
        )
    return start_date, end_date, state, category, rating, sentiment, defaults["sentiment_search"]


def _moneyless_percent(value: Optional[float]) -> str:
    return f"{value:.1%}" if value is not None and np.isfinite(value) else "—"


def _render_kpis(metrics: Dict[str, Optional[float]]) -> None:
    cards = [
        ("Customer Reviews", f"{metrics['total_reviews']:,}", "Unique review IDs after deduplication"),
        ("Written Comments", f"{metrics['written_comments']:,}", "Unique reviews with a title or message"),
        ("Average Rating", f"{metrics['average_rating']:.2f} / 5" if metrics["average_rating"] is not None else "—", "All filtered reviews with a rating"),
        ("Positive Sentiment", _moneyless_percent(metrics["positive_pct"]), "Among reviews with saved sentiment labels"),
        ("Neutral Sentiment", _moneyless_percent(metrics["neutral_pct"]), "Among reviews with saved sentiment labels"),
        ("Negative Sentiment", _moneyless_percent(metrics["negative_pct"]), "Among reviews with saved sentiment labels"),
        ("Rating-Sentiment Agreement", _moneyless_percent(metrics["agreement_pct"]), "Saved rating mapping agreement; not model accuracy"),
        ("Negative Reviews", f"{metrics['negative_reviews']:,}", "Unique reviews with saved negative sentiment"),
    ]
    columns = st.columns(4, gap="medium")
    for index, (label, value, caption) in enumerate(cards):
        with columns[index % 4]:
            st.markdown(
                f"""
                <div class="kpi-card">
                  <div class="kpi-label">{label}</div>
                  <div class="kpi-value">{value}</div>
                  <div class="kpi-caption">{caption}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _render_sentiment_overview(reviews: pd.DataFrame) -> None:
    st.markdown('<div class="section-title">Sentiment overview</div>', unsafe_allow_html=True)
    classified = reviews.loc[reviews["sentiment"].isin(SENTIMENT_ORDER)]
    left, right = st.columns(2, gap="medium")
    with left:
        counts = (
            classified.groupby("sentiment")["review_id"]
            .nunique()
            .reindex(SENTIMENT_ORDER, fill_value=0)
            .rename_axis("sentiment")
            .reset_index(name="reviews")
        )
        if counts["reviews"].sum() == 0:
            st.info("No classified reviews match these filters.")
        else:
            fig = px.pie(
                counts,
                names="sentiment",
                values="reviews",
                hole=0.62,
                color="sentiment",
                color_discrete_map=SENTIMENT_COLORS,
                custom_data=["reviews"],
            )
            fig.update_traces(
                textinfo="percent",
                hovertemplate="%{label}<br>Unique reviews: %{value:,}<br>Share: %{percent}<extra></extra>",
            )
            fig.update_layout(
                height=330,
                margin=dict(l=12, r=12, t=18, b=10),
                paper_bgcolor="white",
                showlegend=True,
                legend_title_text="",
            )
            show_chart(fig, width="stretch", key="sentiment_distribution_chart")
    with right:
        st.markdown('<div class="section-title">Monthly sentiment trends</div>', unsafe_allow_html=True)
        if classified.empty:
            st.info("No dated sentiment predictions match these filters.")
        else:
            monthly = classified.dropna(subset=["review_creation_date"]).copy()
            monthly["month"] = monthly["review_creation_date"].dt.to_period("M").dt.to_timestamp()
            counts = (
                monthly.groupby(["month", "sentiment"])["review_id"]
                .nunique()
                .rename("reviews")
                .reset_index()
            )
            counts["share"] = counts["reviews"] / counts.groupby("month")["reviews"].transform("sum")
            fig = px.line(
                counts,
                x="month",
                y="share",
                color="sentiment",
                markers=True,
                color_discrete_map=SENTIMENT_COLORS,
                custom_data=["reviews"],
                labels={"month": "Review month", "share": "Share of classified reviews", "sentiment": ""},
            )
            fig.update_traces(
                hovertemplate="%{x|%B %Y}<br>%{y:.1%}<br>Unique reviews: %{customdata[0]:,}<extra></extra>"
            )
            fig.update_layout(
                height=330,
                margin=dict(l=12, r=12, t=18, b=10),
                paper_bgcolor="white",
                plot_bgcolor="white",
                yaxis_tickformat=".0%",
                yaxis_gridcolor=GRID,
                xaxis_gridcolor=GRID,
                legend_title_text="",
            )
            show_chart(fig, width="stretch", key="sentiment_monthly_chart")

    left, right = st.columns(2, gap="medium")
    with left:
        st.markdown('<div class="section-title">Review rating distribution</div>', unsafe_allow_html=True)
        ratings = reviews.loc[reviews["review_score"].notna(), ["review_id", "review_score"]].drop_duplicates("review_id")
        if ratings.empty:
            st.info("No numeric review ratings match these filters.")
        else:
            distribution = (
                ratings.groupby("review_score")["review_id"]
                .nunique()
                .reindex([1, 2, 3, 4, 5], fill_value=0)
                .rename_axis("rating")
                .reset_index(name="reviews")
            )
            fig = px.bar(
                distribution,
                x="rating",
                y="reviews",
                color="rating",
                color_continuous_scale=["#FCA5A5", "#FDE68A", "#86EFAC"],
                labels={"rating": "Review rating", "reviews": "Unique reviews"},
            )
            fig.update_layout(
                height=300,
                margin=dict(l=12, r=12, t=18, b=10),
                paper_bgcolor="white",
                plot_bgcolor="white",
                xaxis=dict(dtick=1, title="Review rating"),
                yaxis_gridcolor=GRID,
                coloraxis_showscale=False,
            )
            show_chart(fig, width="stretch", key="review_rating_distribution")
    with right:
        st.markdown('<div class="section-title">Sentiment by review score</div>', unsafe_allow_html=True)
        labeled = classified.dropna(subset=["review_score"])
        if labeled.empty:
            st.info("No classified, rated reviews match these filters.")
        else:
            matrix = pd.crosstab(labeled["review_score"], labeled["sentiment"]).reindex(
                index=[1, 2, 3, 4, 5],
                columns=SENTIMENT_ORDER,
                fill_value=0,
            )
            fig = go.Figure(
                data=go.Heatmap(
                    z=matrix.to_numpy(),
                    x=matrix.columns.tolist(),
                    y=matrix.index.tolist(),
                    text=matrix.to_numpy(),
                    texttemplate="%{text:,}",
                    colorscale=[[0, "#EFF6FF"], [1, BLUE]],
                    colorbar_title="Reviews",
                    hovertemplate="Rating: %{y}<br>Sentiment: %{x}<br>Unique reviews: %{z:,}<extra></extra>",
                )
            )
            fig.update_layout(
                height=300,
                margin=dict(l=12, r=12, t=18, b=10),
                paper_bgcolor="white",
                plot_bgcolor="white",
                xaxis_title="Saved sentiment",
                yaxis_title="Review rating",
            )
            show_chart(fig, width="stretch", key="rating_sentiment_heatmap")
    st.caption(
        "Sentiment percentages are calculated among distinct reviews with a saved sentiment output; "
        "rating-sentiment agreement compares the saved sentiment with the dataset's rating-derived label and is not model accuracy."
    )


def _sentiment_share_chart(
    frame: pd.DataFrame,
    group_column: str,
    name_column: str,
    chart_key: str,
) -> None:
    labeled = frame.loc[frame["sentiment"].isin(SENTIMENT_ORDER) & frame[group_column].notna()]
    if labeled.empty:
        st.info("No classified review context is available for this selection.")
        return
    counts = (
        labeled.groupby([group_column, "sentiment"])["review_id"]
        .nunique()
        .rename("reviews")
        .reset_index()
    )
    counts["share"] = counts["reviews"] / counts.groupby(group_column)["reviews"].transform("sum")
    order = (
        counts.groupby(group_column)["reviews"]
        .sum()
        .sort_values(ascending=False)
        .head(12)
        .index
    )
    counts = counts[counts[group_column].isin(order)]
    counts[group_column] = counts[group_column].astype(str)
    fig = px.bar(
        counts,
        x="share",
        y=group_column,
        color="sentiment",
        barmode="stack",
        orientation="h",
        category_orders={
            group_column: list(reversed([str(value) for value in order])),
            "sentiment": SENTIMENT_ORDER,
        },
        color_discrete_map=SENTIMENT_COLORS,
        custom_data=["reviews"],
        labels={group_column: name_column, "share": "Share of classified reviews"},
    )
    fig.update_traces(
        hovertemplate="%{y}<br>%{data.name}: %{x:.1%}<br>Unique reviews: %{customdata[0]:,}<extra></extra>"
    )
    fig.update_layout(
        height=370,
        margin=dict(l=12, r=12, t=18, b=10),
        paper_bgcolor="white",
        plot_bgcolor="white",
        xaxis_tickformat=".0%",
        xaxis_gridcolor=GRID,
        yaxis_gridcolor=GRID,
        legend_title_text="",
    )
    show_chart(fig, width="stretch", key=chart_key)


def negative_keyword_counts(
    reviews: pd.DataFrame,
    saved_keywords: pd.DataFrame,
) -> pd.DataFrame:
    """Count distinct filtered negative reviews containing saved keyword terms."""
    negative = reviews.loc[reviews["sentiment"].eq("negative")]
    if negative.empty:
        return pd.DataFrame(columns=["Keyword", "Negative review count", "Saved score"])
    text = (
        negative["review_comment_title"].fillna("").astype(str)
        + " "
        + negative["review_comment_message"].fillna("").astype(str)
    )
    rows = []
    for row in saved_keywords.dropna(subset=["Keyword", "Score"]).itertuples(index=False):
        keyword = str(row.Keyword).strip()
        if not keyword:
            continue
        pattern = re.compile(r"(?<!\w)" + re.escape(keyword) + r"(?!\w)", re.IGNORECASE)
        count = int(text.map(lambda value: bool(pattern.search(value))).sum())
        rows.append((keyword, count, float(row.Score)))
    return pd.DataFrame(
        rows,
        columns=["Keyword", "Negative review count", "Saved score"],
    ).sort_values(
        ["Negative review count", "Saved score"],
        ascending=False,
        ignore_index=True,
    )


def _render_feedback_analysis(
    context: pd.DataFrame,
    negative_keywords: pd.DataFrame,
    reviews: pd.DataFrame,
) -> None:
    st.markdown('<div class="section-title">Customer feedback analysis</div>', unsafe_allow_html=True)
    left, right = st.columns(2, gap="medium")
    with left:
        st.markdown('<div class="section-title">Category-wise sentiment</div>', unsafe_allow_html=True)
        _sentiment_share_chart(
            context,
            "product_category_name_english",
            "Product category",
            "sentiment_category_chart",
        )
    with right:
        st.markdown('<div class="section-title">State-wise sentiment</div>', unsafe_allow_html=True)
        _sentiment_share_chart(
            context,
            "customer_state",
            "Customer state",
            "sentiment_state_chart",
        )
    st.caption(
        "Category counts use distinct review IDs per order/category association; one order review may be associated with multiple product categories, so category totals are not additive."
    )

    left, right = st.columns(2, gap="medium")
    with left:
        st.markdown('<div class="section-title">Delivery status versus sentiment</div>', unsafe_allow_html=True)
        delivery = context.copy()
        delivery["delivery_status"] = delivery["delivery_status"].fillna("(Unknown)")
        _sentiment_share_chart(
            delivery,
            "delivery_status",
            "Historical delivery status",
            "sentiment_delivery_chart",
        )
    with right:
        st.markdown('<div class="section-title">Most common negative-feedback keywords</div>', unsafe_allow_html=True)
        keywords = negative_keyword_counts(reviews, negative_keywords).head(12).sort_values(
            "Negative review count"
        )
        if keywords.empty:
            st.info("No negative review text or saved keyword terms are available for this selection.")
        else:
            fig = px.bar(
                keywords,
                x="Negative review count",
                y="Keyword",
                orientation="h",
                color_discrete_sequence=[RED],
                custom_data=["Saved score"],
                labels={
                    "Negative review count": "Distinct negative reviews containing term",
                    "Keyword": "Keyword",
                },
            )
            fig.update_traces(
                hovertemplate="%{y}<br>Negative reviews: %{x:,}<br>Saved source score: %{customdata[0]:.2f}<extra></extra>"
            )
            fig.update_layout(
                height=370,
                margin=dict(l=12, r=12, t=18, b=10),
                paper_bgcolor="white",
                plot_bgcolor="white",
                xaxis_gridcolor=GRID,
                yaxis_gridcolor=GRID,
            )
            show_chart(fig, width="stretch", key="negative_keyword_chart")
        st.caption(
            "Terms come from negative_review_keywords.csv. Counts are recomputed from filtered original review text, with each unique negative review counted once per term; saved scores are not frequencies."
        )


def _filtered_explorer(
    reviews: pd.DataFrame,
    query: str,
) -> pd.DataFrame:
    if not query.strip():
        return reviews.copy()
    title = reviews["review_comment_title"].fillna("").astype(str)
    message = reviews["review_comment_message"].fillna("").astype(str)
    mask = title.str.contains(query, case=False, regex=False) | message.str.contains(
        query, case=False, regex=False
    )
    return reviews.loc[mask].copy()


def review_csv_bytes(reviews: pd.DataFrame) -> bytes:
    """Serialize filtered review records while preserving UTF-8 Portuguese text."""
    return reviews.loc[:, list(EXPLORER_COLUMNS)].to_csv(index=False).encode("utf-8-sig")


def _render_explorer(reviews: pd.DataFrame) -> None:
    st.markdown('<div class="section-title">Review explorer</div>', unsafe_allow_html=True)
    query = st.text_input(
        "Search original review text",
        key="sentiment_search",
        placeholder="Search title or review message (original language)",
    )
    explorer = _filtered_explorer(reviews, query)
    st.caption(f"{len(explorer):,} unique reviews match the current filters and search.")
    st.dataframe(
        explorer[list(EXPLORER_COLUMNS)].sort_values(
            "review_creation_date", ascending=False, na_position="last"
        ),
        width="stretch",
        hide_index=True,
        column_config={
            "review_creation_date": st.column_config.DateColumn("Review date"),
            "review_score": st.column_config.NumberColumn("Rating", format="%d / 5"),
            "sentiment": st.column_config.TextColumn("Saved sentiment"),
            "sentiment_confidence": st.column_config.NumberColumn("Saved score", format="%.3f"),
            "sentiment_agreement": st.column_config.CheckboxColumn(
                "Rating mapping agreement"
            ),
            "review_comment_title": st.column_config.TextColumn("Original title"),
            "review_comment_message": st.column_config.TextColumn("Original review text"),
        },
    )
    st.download_button(
        "Download filtered reviews",
        data=review_csv_bytes(explorer),
        file_name="commerceiq_filtered_customer_reviews.csv",
        mime="text/csv",
        key="sentiment_review_download",
    )


LIVE_REVIEW_EXAMPLES = {
    "Portuguese · Positive": "Produto chegou antes do prazo. Excelente!",
    "Portuguese · Neutral": "O pacote chegou ontem.",
    "Portuguese · Negative": "Produto muito caro e de baixa qualidade.",
    "English · Positive": "I love this product. It works perfectly and arrived on time.",
    "English · Neutral": "The package arrived on Tuesday. The item is blue and matches the listing.",
    "English · Negative": "The product is terrible, poor quality, and stopped working after one day.",
}


def _load_sentiment_example() -> None:
    example = st.session_state.get("sentiment_nlp_example")
    if example in LIVE_REVIEW_EXAMPLES:
        st.session_state["sentiment_nlp_text"] = LIVE_REVIEW_EXAMPLES[example]


def _render_live_sentiment_result(
    result: SentimentResult,
    analyzed_text: str,
    current_text: str,
) -> None:
    if analyzed_text != current_text:
        return

    color = SENTIMENT_COLORS[result.sentiment]
    st.markdown(
        f"""
        <div style="background:#fff;border:1px solid #E5EAF1;border-left:5px solid {color};
                    border-radius:12px;padding:16px 18px;margin:12px 0">
          <div style="font-size:12px;color:#64748B;margin-bottom:5px">Predicted sentiment</div>
          <div style="font-size:24px;font-weight:700;color:{color};text-transform:capitalize">
            {result.sentiment}
          </div>
          <div style="font-size:12px;color:#64748B;margin-top:6px">
            Uncalibrated model scores · not guaranteed confidence or measured accuracy
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    score_frame = pd.DataFrame(
        {
            "Sentiment": SENTIMENT_ORDER,
            "Uncalibrated score": [result.scores[label] for label in SENTIMENT_ORDER],
        }
    )
    figure = px.bar(
        score_frame,
        x="Sentiment",
        y="Uncalibrated score",
        color="Sentiment",
        category_orders={"Sentiment": SENTIMENT_ORDER},
        color_discrete_map=SENTIMENT_COLORS,
        text=score_frame["Uncalibrated score"].map(lambda score: f"{score:.1%}"),
    )
    figure.update_traces(
        textposition="outside",
        hovertemplate="%{x}<br>Uncalibrated score: %{y:.1%}<extra></extra>",
    )
    figure.update_layout(
        template="plotly_white",
        height=300,
        margin=dict(l=12, r=16, t=18, b=12),
        font=dict(family="Inter, Segoe UI, sans-serif", color=NAVY, size=12),
        showlegend=False,
        yaxis=dict(title="Uncalibrated model score", range=[0, 1.08], tickformat=".0%", gridcolor=GRID),
    )
    show_chart(figure, width="stretch", key="live_sentiment_score_chart")
    if result.was_truncated:
        st.warning(
            f"This review contained {result.token_count:,} tokens; inference used the first "
            f"{MODEL_MAX_TOKENS} tokens because the model input was truncated."
        )
    st.caption(
        f"Model: {MODEL_ID} · CPU inference · {result.token_count:,} tokenized input tokens "
        f"(maximum used: {MODEL_MAX_TOKENS})."
    )


def _render_nlp_prediction() -> None:
    st.markdown('<div class="section-title">Live Sentiment Prediction</div>', unsafe_allow_html=True)
    st.markdown(
        "Classify a new review in Portuguese, English, or another language supported by the pretrained multilingual model. "
        "Original review text is passed to the tokenizer without additional normalization."
    )
    st.caption(
        f"Model: `{MODEL_ID}` · CPU only · tested with `torch=={TESTED_TORCH_VERSION}` and "
        f"`transformers=={TESTED_TRANSFORMERS_VERSION}`. The first inference needs network access "
        "unless the model is already cached; approximately 1.12 GB of model files are stored in the "
        "user Hugging Face cache, outside this project. Allow about 4 GB of available RAM and 1.2 GB "
        "of cache disk space. Scores are uncalibrated and do not establish classification accuracy."
    )
    with st.expander("Model setup and deployment requirements"):
        st.markdown(
            "Install the pinned dependencies from `requirements.txt`. "
            "The model's configured "
            "sentiment labels are checked every time its cached resources are loaded."
        )
        st.code(
            "python -m pip install -r requirements.txt",
            language="powershell",
        )
        st.caption(
            "The deployment bundle supplies the offline model. For development, use a pre-populated "
            "Hugging Face cache or allow the first download."
        )

    example_options = ["Choose an example..."] + list(LIVE_REVIEW_EXAMPLES)
    st.selectbox(
        "Example reviews",
        example_options,
        key="sentiment_nlp_example",
        on_change=_load_sentiment_example,
    )
    if "sentiment_nlp_text" not in st.session_state:
        st.session_state["sentiment_nlp_text"] = ""
    review_text = st.text_area(
        "Review text",
        max_chars=MAX_REVIEW_CHARACTERS,
        key="sentiment_nlp_text",
        placeholder="Paste or type a customer review in a supported language.",
        help=f"Up to {MAX_REVIEW_CHARACTERS:,} characters. Model input is truncated to {MODEL_MAX_TOKENS} tokens.",
    )
    st.caption(f"{len(review_text):,} / {MAX_REVIEW_CHARACTERS:,} characters")

    if st.button("Analyze Sentiment", key="sentiment_nlp_predict", type="primary"):
        st.session_state.pop("sentiment_nlp_result", None)
        st.session_state.pop("sentiment_nlp_analyzed_text", None)
        try:
            with st.spinner("Loading the pretrained model if needed and analyzing on CPU..."):
                result = predict_sentiment(review_text)
            st.session_state["sentiment_nlp_result"] = result
            st.session_state["sentiment_nlp_analyzed_text"] = review_text
        except SentimentInputError as exc:
            st.warning(str(exc))
        except (SentimentModelError, SentimentInferenceError) as exc:
            st.error(str(exc))
            st.info("Historical sentiment analytics above remain available.")

    result = st.session_state.get("sentiment_nlp_result")
    analyzed_text = st.session_state.get("sentiment_nlp_analyzed_text")
    if isinstance(result, SentimentResult) and isinstance(analyzed_text, str):
        _render_live_sentiment_result(result, analyzed_text, review_text)


def _render_business_insights(
    reviews: pd.DataFrame,
    context: pd.DataFrame,
) -> None:
    st.markdown('<div class="section-title">Customer satisfaction insights</div>', unsafe_allow_html=True)
    metrics = _kpis(reviews)
    insights: List[Tuple[str, str]] = []
    if metrics["negative_pct"] is not None:
        insights.append(
            (
                "Negative feedback",
                f"{metrics['negative_pct']:.1%} of {metrics['classified_reviews']:,} classified reviews are negative. "
                "Review recurring quality, description, and fulfillment issues before prioritizing corrective work.",
            )
        )
    if metrics["average_rating"] is not None:
        insights.append(
            (
                "Customer rating",
                f"Average rating is {metrics['average_rating']:.2f} / 5 across {metrics['total_reviews']:,} unique reviews.",
            )
        )
    category_reviews = context.loc[
        context["product_category_name_english"].notna()
        & context["sentiment"].isin(SENTIMENT_ORDER)
    ]
    if not category_reviews.empty:
        category_counts = (
            category_reviews.groupby("product_category_name_english")
            .apply(
                lambda group: pd.Series(
                    {
                        "reviews": group["review_id"].nunique(),
                        "negative_share": group.loc[
                            group["sentiment"].eq("negative"), "review_id"
                        ].nunique()
                        / max(group["review_id"].nunique(), 1),
                    }
                ),
                include_groups=False,
            )
            .sort_values(["negative_share", "reviews"], ascending=False)
        )
        top = category_counts.iloc[0]
        insights.append(
            (
                "Category attention",
                f"{category_counts.index[0]} has the highest observed negative share "
                f"({top['negative_share']:.1%}; {int(top['reviews']):,} distinct review IDs in this category association).",
            )
        )
    if not insights:
        st.info("No satisfaction insights can be calculated for the current filters.")
        return
    columns = st.columns(min(3, len(insights)), gap="medium")
    for index, (label, text) in enumerate(insights):
        with columns[index % len(columns)]:
            st.markdown(
                f"""
                <div class="insight-card">
                  <div class="insight-label">{label}</div>
                  <div class="insight-value">{text}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_customer_sentiment(data: Dict[str, pd.DataFrame]) -> None:
    """Render the sixth CommerceIQ dashboard page."""
    st.markdown(
        '<div class="page-eyebrow">CommerceIQ · Voice of Customer</div>'
        '<h1 class="page-title">Customer Sentiment Analysis</h1>'
        '<div class="page-subtitle">Explore historical customer reviews, saved sentiment outputs, and satisfaction patterns.</div>',
        unsafe_allow_html=True,
    )
    try:
        raw_reviews = load_clean_reviews()
        summary, negative_keywords = load_sentiment_references()
        predictions = data.get("customer_sentiment")
        orders = data.get("orders")
        product_sales = data.get("product_sales")
        if predictions is None or orders is None or product_sales is None:
            raise ValueError("Shared sentiment, order, or product data was not provided.")
        reviews, context, duplicate_prediction_rows = prepare_review_data(
            raw_reviews,
            predictions,
            orders,
            product_sales,
        )
        filters = _filters(context)
        filtered_reviews, filtered_context = filter_review_data(
            reviews,
            context,
            filters[0],
            filters[1],
            filters[2],
            filters[3],
            filters[4],
            filters[5],
        )
    except (FileNotFoundError, ValueError, OSError, pd.errors.ParserError) as exc:
        st.error(f"Customer sentiment data could not be prepared: {exc}")
        return

    metrics = _kpis(filtered_reviews)
    _render_kpis(metrics)
    source_rows = int(summary["Review_Count"].sum(skipna=True))
    st.caption(
        f"Historical review data only. Dashboard counts use unique review IDs. The saved sentiment summary contains "
        f"{source_rows:,} classifier-output rows; {duplicate_prediction_rows:,} repeated prediction rows were excluded "
        "from review counts. Sentiment percentages use classified reviews only; unavailable predictions are not treated as neutral."
    )

    _render_tabs(filtered_reviews, filtered_context, negative_keywords)


@st.fragment
def _render_tabs(filtered_reviews, filtered_context, negative_keywords):
    # Keep the widget value when its tab is not rendered.
    if "sentiment_search" in st.session_state:
        st.session_state["sentiment_search"] = st.session_state["sentiment_search"]
    overview_tab, feedback_tab, explorer_tab, nlp_tab = st.tabs(
        ["Sentiment overview", "Customer feedback", "Review explorer", "Text prediction"],
        key="customer_sentiment_tabs", on_change="rerun",
    )
    if overview_tab.open:
        with overview_tab:
            _render_sentiment_overview(filtered_reviews)
            _render_business_insights(filtered_reviews, filtered_context)
    if feedback_tab.open:
        with feedback_tab:
            _render_feedback_analysis(filtered_context, negative_keywords, filtered_reviews)
            _render_business_insights(filtered_reviews, filtered_context)
    if explorer_tab.open:
        with explorer_tab:
            _render_explorer(filtered_reviews)
    with nlp_tab:
        _render_nlp_prediction()
