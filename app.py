"""Interactive Movie Rating Analysis, EDA, and Prediction Dashboard."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from src.analysis import run_exploratory_analysis
from src.cleaning import audit_and_clean_movie_data
from src.data_loader import (
    DEFAULT_DATA_PATH,
    compute_kpis,
    explode_genre_counts,
    filter_movie_data,
    get_unique_genres,
    load_movie_data,
)
from src.models import GENRE_FEATURES, predict_single_movie, train_and_evaluate_models

IMDB_GOLD = "#F5C518"
BLUE_ACCENT = "#38BDF8"
GREEN_ACCENT = "#10B981"
RED_ACCENT = "#EF4444"
TIER_COLORS = alt.Scale(
    domain=["Acclaimed (8.0+)", "Solid (7.0–7.9)", "Mixed (5.5–6.9)", "Low (<5.5)"],
    range=[GREEN_ACCENT, IMDB_GOLD, BLUE_ACCENT, RED_ACCENT],
)

st.set_page_config(
    page_title="Movie Rating Analysis & Prediction",
    page_icon="⭐",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data
def get_dataset(uploaded_file) -> tuple[pd.DataFrame, dict]:
    if uploaded_file is not None:
        raw_df = load_movie_data(uploaded_file)
        report = {
            "raw_row_count": int(len(raw_df)),
            "cleaned_row_count": int(len(raw_df)),
            "rows_removed": 0,
            "missing_values_before": {},
            "missing_values_after": {col: int(raw_df[col].isna().sum()) for col in raw_df.columns},
            "cleaning_steps_applied": ["Standardized uploaded CSV fields via load_movie_data"],
        }
        return raw_df, report
    return audit_and_clean_movie_data(DEFAULT_DATA_PATH, output_csv_path=None, report_path=None)


@st.cache_resource
def get_trained_models(df_len: int, _df: pd.DataFrame) -> dict:
    return train_and_evaluate_models(_df, output_path=None)


def render_overview_tab(filtered_df: pd.DataFrame) -> None:
    row1_left, row1_right = st.columns([2, 1])
    with row1_left:
        st.subheader("IMDb Rating Distribution")
        hist = (
            alt.Chart(filtered_df)
            .mark_bar(color=IMDB_GOLD, cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
            .encode(
                x=alt.X("imdb_rating:Q", bin=alt.Bin(maxbins=14), title="IMDb Rating"),
                y=alt.Y("count():Q", title="Movies"),
                tooltip=[alt.Tooltip("count():Q", title="Movies")],
            )
            .properties(height=280)
        )
        st.altair_chart(hist, width="stretch")

    with row1_right:
        st.subheader("Rating Tiers")
        tier_counts = filtered_df["rating_tier"].value_counts().rename_axis("tier").reset_index(name="count")
        donut = (
            alt.Chart(tier_counts)
            .mark_arc(innerRadius=55, outerRadius=95)
            .encode(
                theta=alt.Theta("count:Q"),
                color=alt.Color("tier:N", scale=TIER_COLORS, legend=alt.Legend(title="Tier")),
                tooltip=["tier:N", "count:Q"],
            )
            .properties(height=280)
        )
        st.altair_chart(donut, width="stretch")

    row2_left, row2_right = st.columns(2)
    with row2_left:
        st.subheader("Top Genres by Average IMDb Rating")
        top_genres = explode_genre_counts(filtered_df, top_n=10)
        genre_chart = (
            alt.Chart(top_genres)
            .mark_bar(color=IMDB_GOLD, cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
            .encode(
                x=alt.X("avg_imdb:Q", title="Average IMDb Rating", scale=alt.Scale(domain=[0, 10])),
                y=alt.Y("genre:N", sort="-x", title=None),
                tooltip=["genre:N", "avg_imdb:Q", "count:Q"],
            )
            .properties(height=320)
        )
        st.altair_chart(genre_chart, width="stretch")

    with row2_right:
        st.subheader("Critics (RT %) vs. Audience (IMDb)")
        scatter = (
            alt.Chart(filtered_df)
            .mark_circle(size=75, opacity=0.85)
            .encode(
                x=alt.X("rotten_tomatoes_pct:Q", title="Rotten Tomatoes (%)"),
                y=alt.Y("imdb_rating:Q", title="IMDb Rating", scale=alt.Scale(domain=[2, 10])),
                color=alt.Color("rating_tier:N", scale=TIER_COLORS, legend=alt.Legend(title="Tier")),
                tooltip=["title:N", "release_year:O", "imdb_rating:Q", "rotten_tomatoes_pct:Q"],
            )
            .properties(height=320)
        )
        st.altair_chart(scatter, width="stretch")

    row3_left, row3_right = st.columns(2)
    with row3_left:
        st.subheader("Average Rating by Decade")
        dec = (
            filtered_df.dropna(subset=["decade", "imdb_rating"])
            .assign(decade=lambda d: d["decade"].astype(int).astype(str) + "s")
            .groupby("decade", as_index=False)
            .agg(count=("movie_id", "size"), avg_imdb=("imdb_rating", "mean"))
        )
        dec_chart = (
            alt.Chart(dec)
            .mark_bar(color=BLUE_ACCENT, cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("decade:N", title="Decade"),
                y=alt.Y("avg_imdb:Q", title="Avg IMDb Rating", scale=alt.Scale(domain=[0, 10])),
                tooltip=["decade:N", alt.Tooltip("avg_imdb:Q", format=".2f"), "count:Q"],
            )
            .properties(height=280)
        )
        st.altair_chart(dec_chart, width="stretch")

    with row3_right:
        st.subheader("Streaming Platform Catalog")
        plat = (
            filtered_df.groupby("streaming_platform", as_index=False)
            .agg(count=("movie_id", "size"), avg_imdb=("imdb_rating", "mean"))
        )
        plat_chart = (
            alt.Chart(plat)
            .mark_bar(color=GREEN_ACCENT, cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
            .encode(
                x=alt.X("count:Q", title="Movies"),
                y=alt.Y("streaming_platform:N", sort="-x", title=None),
                tooltip=["streaming_platform:N", "count:Q", alt.Tooltip("avg_imdb:Q", format=".2f")],
            )
            .properties(height=280)
        )
        st.altair_chart(plat_chart, width="stretch")


def render_cleaning_eda_tab(filtered_df: pd.DataFrame, cleaning_report: dict) -> None:
    summary = run_exploratory_analysis(filtered_df, output_path=None)

    st.subheader("Key Analytical Findings")
    for insight in summary["key_insights"]:
        st.markdown(f"- {insight}")

    st.divider()
    left, right = st.columns(2)
    with left:
        st.subheader("Data Cleaning Audit")
        st.write(
            f"Raw rows: **{cleaning_report['raw_row_count']:,}** | "
            f"Cleaned rows: **{cleaning_report['cleaned_row_count']:,}** | "
            f"Duplicates removed: **{cleaning_report['rows_removed']}**"
        )
        for step in cleaning_report["cleaning_steps_applied"]:
            st.markdown(f"✓ {step}")

        if cleaning_report["missing_values_before"]:
            audit_rows = [
                {
                    "Column": col,
                    "Missing Before": before_cnt,
                    "Missing After": cleaning_report["missing_values_after"].get(col, 0),
                }
                for col, before_cnt in cleaning_report["missing_values_before"].items()
                if before_cnt > 0 or cleaning_report["missing_values_after"].get(col, 0) > 0
            ]
            if audit_rows:
                st.dataframe(pd.DataFrame(audit_rows), width="stretch", hide_index=True)

    with right:
        st.subheader("Statistical & Correlation Summary")
        ims = summary["imdb_stats"]
        corrs = summary["correlations_with_imdb"]
        stats_df = pd.DataFrame(
            [
                {"Metric": "IMDb Mean ± Std", "Value": f"{ims['mean']} ± {ims['std']}"},
                {"Metric": "IMDb Median (IQR)", "Value": f"{ims['median']} ({ims['q25']}–{ims['q75']})"},
                {"Metric": "Rotten Tomatoes Median", "Value": f"{summary['rotten_tomatoes_stats']['median']}%"},
                {"Metric": "High-Rated Share (7.5+)", "Value": f"{summary['high_rated_pct']}%"},
                {"Metric": "Corr(IMDb, Rotten Tomatoes)", "Value": f"r = {corrs['rotten_tomatoes_pct']}"},
                {"Metric": "Corr(IMDb, Runtime)", "Value": f"r = {corrs['runtime_min']}"},
                {"Metric": "Corr(IMDb, Log Votes)", "Value": f"r = {corrs['log_votes_k']}"},
                {"Metric": "Corr(IMDb, Budget)", "Value": f"r = {corrs['budget_musd']}"},
            ]
        )
        st.dataframe(stats_df, width="stretch", hide_index=True)


def render_prediction_models_tab(raw_df: pd.DataFrame) -> None:
    if len(raw_df) < 20:
        st.info("Upload a dataset with at least 20 movies to train models.")
        return

    bundle = get_trained_models(len(raw_df), raw_df)
    eval_data = bundle["evaluation"]
    clf = eval_data["classification_task"]
    lr = clf["logistic_regression"]
    nb = clf["naive_bayes"]
    reg = eval_data["regression_task"]

    st.subheader("1. High-Rated Classifier (`IMDb ≥ 7.5`)")
    st.caption(
        "Trained on release year, runtime, budget, log-votes, MPAA rating, streaming platform, and genres (rating scores excluded to avoid target leakage)."
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("LogReg Accuracy", f"{lr['accuracy'] * 100:.1f}%")
    m2.metric("LogReg F1 Score", f"{lr['f1_score'] * 100:.1f}%")
    m3.metric("Naive Bayes Accuracy", f"{nb['accuracy'] * 100:.1f}%")
    m4.metric("Train / Test Split", f"{clf['train_samples']} / {clf['test_samples']}")

    left, right = st.columns(2)
    with left:
        st.markdown("**Top Predictive Features (Logistic Regression Weights)**")
        weights_df = pd.DataFrame(clf["top_feature_weights"][:10])
        weights_df["Direction"] = weights_df["weight"].apply(lambda w: "High-Rated (+)" if w >= 0 else "Standard (-)")
        fi_chart = (
            alt.Chart(weights_df)
            .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
            .encode(
                x=alt.X("weight:Q", title="Standardized Weight"),
                y=alt.Y("feature:N", sort="-x", title=None),
                color=alt.Color(
                    "Direction:N",
                    scale=alt.Scale(domain=["Standard (-)", "High-Rated (+)"], range=[RED_ACCENT, GREEN_ACCENT]),
                ),
                tooltip=["feature:N", "weight:Q", "Direction:N"],
            )
            .properties(height=320)
        )
        st.altair_chart(fi_chart, width="stretch")

    with right:
        st.markdown("**Confusion Matrix (Logistic Regression Test Set)**")
        cm = lr["confusion_matrix"]
        cm_df = pd.DataFrame(
            [
                {"Actual": "< 7.5", "Predicted": "< 7.5", "Count": cm["tn"]},
                {"Actual": "< 7.5", "Predicted": "7.5+", "Count": cm["fp"]},
                {"Actual": "7.5+", "Predicted": "< 7.5", "Count": cm["fn"]},
                {"Actual": "7.5+", "Predicted": "7.5+", "Count": cm["tp"]},
            ]
        )
        cm_chart = (
            alt.Chart(cm_df)
            .mark_rect()
            .encode(
                x=alt.X("Predicted:N", title="Predicted Class"),
                y=alt.Y("Actual:N", title="Actual Class"),
                color=alt.Color("Count:Q", scale=alt.Scale(scheme="blues")),
                tooltip=["Actual:N", "Predicted:N", "Count:Q"],
            )
            .properties(height=320)
        )
        text = cm_chart.mark_text(baseline="middle", fontSize=22, fontWeight="bold").encode(
            text="Count:Q", color=alt.value("#FFFFFF")
        )
        st.altair_chart(cm_chart + text, width="stretch")

    st.divider()
    st.subheader("2. Numeric IMDb Rating Prediction (`Ridge Regression`)")
    r1, r2, r3 = st.columns(3)
    r1.metric("Ridge Test MAE", f"{reg['ridge_regression']['mae_rating']}")
    r2.metric("Mean Baseline MAE", f"{reg['mean_baseline']['mae_rating']}")
    r3.metric("Ridge R² Score", f"{reg['ridge_regression']['r2_score']}")
    st.dataframe(pd.DataFrame(reg["sample_predictions"]), width="stretch", hide_index=True)

    st.divider()
    st.subheader("3. Interactive Live Rating Predictor")
    with st.form("movie_predictor_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            in_year = st.number_input("Release Year", min_value=1960, max_value=2030, value=2024)
            in_runtime = st.slider("Runtime (min)", min_value=75, max_value=220, value=142)
        with c2:
            in_budget = st.number_input("Budget ($M)", min_value=1.0, max_value=400.0, value=65.0)
            in_votes = st.number_input("IMDb Votes (thousands)", min_value=10.0, max_value=3000.0, value=550.0)
        with c3:
            in_mpaa = st.selectbox("MPAA Rating", options=bundle["feature_metadata"]["top_mpaa"])
            in_plat = st.selectbox("Streaming Platform", options=bundle["feature_metadata"]["top_platforms"])
        in_genres = st.multiselect("Genres", options=GENRE_FEATURES, default=["Drama", "Sci-Fi"])
        submitted = st.form_submit_button("Predict Rating Tier & IMDb Score")

    if submitted:
        pred = predict_single_movie(
            bundle,
            release_year=int(in_year),
            runtime_min=int(in_runtime),
            budget_musd=float(in_budget),
            votes_k=float(in_votes),
            mpaa_rating=in_mpaa,
            streaming_platform=in_plat,
            genres=in_genres or ["Drama"],
        )
        p1, p2, p3 = st.columns(3)
        p1.metric("Predicted Tier", pred["predicted_class"])
        p2.metric("High-Rated Probability", f"{pred['probability_high_rated'] * 100:.1f}%")
        p3.metric("Predicted IMDb Score", f"{pred['predicted_imdb_rating']} / 10")


def render_explorer_tab(filtered_df: pd.DataFrame) -> None:
    st.subheader("Explore Matching Movies")
    cols = [
        "title",
        "release_year",
        "genre",
        "director",
        "mpaa_rating",
        "runtime_min",
        "imdb_rating",
        "rotten_tomatoes_pct",
        "streaming_platform",
    ]
    st.dataframe(
        filtered_df[cols].sort_values(by=["imdb_rating", "release_year"], ascending=[False, False]),
        width="stretch",
        hide_index=True,
    )
    csv_bytes = filtered_df.drop(columns=["genres_list"], errors="ignore").to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download Filtered Cleaned CSV",
        data=csv_bytes,
        file_name="movie_ratings_filtered_cleaned.csv",
        mime="text/csv",
    )


def main() -> None:
    st.title("⭐ Movie Rating Analysis & Prediction")
    st.caption(
        "End-to-end Data Cleaning, Exploratory Rating Analysis, Visualization, and Prediction Models across IMDb & Rotten Tomatoes."
    )

    with st.sidebar:
        st.header("Dataset & Filters")
        uploaded_file = st.file_uploader("Upload Movie Ratings CSV (optional)", type=["csv"])
        raw_df, cleaning_report = get_dataset(uploaded_file)

        search_query = st.text_input("Search title, director, or genre", placeholder="e.g. Nolan, Parasite")

        valid_years = raw_df["release_year"].dropna()
        min_y = int(valid_years.min()) if not valid_years.empty else 1970
        max_y = int(valid_years.max()) if not valid_years.empty else 2024
        year_range = st.slider("Release Year Range", min_value=min_y, max_value=max_y, value=(min_y, max_y))

        min_imdb = st.slider("Minimum IMDb Rating", min_value=0.0, max_value=9.5, value=0.0, step=0.5)
        selected_mpaa = st.multiselect("MPAA Rating", options=sorted(raw_df["mpaa_rating"].unique().tolist()))
        selected_genres = st.multiselect("Genre", options=get_unique_genres(raw_df))
        selected_platforms = st.multiselect(
            "Streaming Platform", options=sorted(raw_df["streaming_platform"].unique().tolist())
        )

    filtered_df = filter_movie_data(
        raw_df,
        year_range=year_range,
        mpaa_ratings=selected_mpaa,
        genres=selected_genres,
        platforms=selected_platforms,
        min_imdb=min_imdb,
        search_query=search_query,
    )

    kpis = compute_kpis(filtered_df)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Movies", f"{kpis['total_movies']:,}")
    c2.metric("Average IMDb", f"{kpis['avg_imdb']}" if kpis["avg_imdb"] is not None else "N/A")
    c3.metric("Median RT %", f"{kpis['median_rt']}%" if kpis["median_rt"] is not None else "N/A")
    c4.metric("High-Rated (7.5+)", f"{kpis['high_rated_pct']}%")
    c5.metric("Median Box Office", f"${kpis['median_box_office']}M" if kpis["median_box_office"] is not None else "N/A")

    if filtered_df.empty:
        st.warning("No movies match your current filters.")
        return

    t1, t2, t3, t4 = st.tabs(
        ["📊 Overview & Visualizations", "🧹 Data Cleaning & EDA", "🤖 Prediction Models", "🔍 Catalog Explorer"]
    )
    with t1:
        render_overview_tab(filtered_df)
    with t2:
        render_cleaning_eda_tab(filtered_df, cleaning_report)
    with t3:
        render_prediction_models_tab(raw_df)
    with t4:
        render_explorer_tab(filtered_df)


if __name__ == "__main__":
    main()
