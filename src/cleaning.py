"""Data cleaning pipeline and quality audit for Movie Rating Analysis."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.data_loader import DEFAULT_DATA_PATH, load_movie_data

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CLEANED_DATA_PATH = PROJECT_ROOT / "data" / "movie_ratings_cleaned.csv"
CLEANING_REPORT_PATH = PROJECT_ROOT / "outputs" / "cleaning_report.json"


def audit_and_clean_movie_data(
    raw_csv_path: str | Path = DEFAULT_DATA_PATH,
    output_csv_path: str | Path | None = CLEANED_DATA_PATH,
    report_path: str | Path | None = CLEANING_REPORT_PATH,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run deduplication, imputation, feature derivation, and export cleaned CSV + audit JSON."""
    raw_df = pd.read_csv(raw_csv_path)
    missing_before = {col: int(raw_df[col].isna().sum()) for col in raw_df.columns}
    dup_title_year = int(raw_df.duplicated(subset=["title", "release_year"]).sum())

    cleaned_df = load_movie_data(raw_csv_path)
    cleaned_df = (
        cleaned_df.drop_duplicates(subset=["movie_id"])
        .drop_duplicates(subset=["title", "release_year"])
        .reset_index(drop=True)
    )
    rows_removed = int(len(raw_df) - len(cleaned_df))

    # Numeric imputations
    cleaned_df["has_box_office"] = cleaned_df["box_office_musd"].notna() & (cleaned_df["box_office_musd"] > 0)
    median_budget = float(cleaned_df["budget_musd"].median()) if cleaned_df["budget_musd"].notna().any() else 50.0
    cleaned_df["budget_musd"] = cleaned_df["budget_musd"].fillna(round(median_budget, 1))
    cleaned_df["box_office_musd"] = cleaned_df["box_office_musd"].fillna(0.0)

    median_rt = float(cleaned_df["rotten_tomatoes_pct"].median()) if cleaned_df["rotten_tomatoes_pct"].notna().any() else 70.0
    cleaned_df["rotten_tomatoes_pct"] = cleaned_df["rotten_tomatoes_pct"].fillna(round(median_rt, 1))

    median_runtime = float(cleaned_df["runtime_min"].median()) if cleaned_df["runtime_min"].notna().any() else 120.0
    cleaned_df["runtime_min"] = cleaned_df["runtime_min"].fillna(round(median_runtime, 0))

    median_votes = float(cleaned_df["votes_k"].median()) if cleaned_df["votes_k"].notna().any() else 250.0
    cleaned_df["votes_k"] = cleaned_df["votes_k"].fillna(round(median_votes, 1))

    # Derived analytical columns
    cleaned_df["genre_count"] = cleaned_df["genres_list"].apply(len)
    cleaned_df["roi_ratio"] = cleaned_df.apply(
        lambda row: round(row["box_office_musd"] / row["budget_musd"], 2)
        if row["has_box_office"] and row["budget_musd"] > 0
        else 0.0,
        axis=1,
    )
    cleaned_df["critic_audience_gap"] = (
        cleaned_df["rotten_tomatoes_pct"] - cleaned_df["imdb_rating"] * 10.0
    ).round(1)

    export_cols = [
        "movie_id",
        "title",
        "release_year",
        "decade",
        "genre",
        "primary_genre",
        "genre_count",
        "director",
        "mpaa_rating",
        "runtime_min",
        "budget_musd",
        "box_office_musd",
        "has_box_office",
        "roi_ratio",
        "imdb_rating",
        "rotten_tomatoes_pct",
        "critic_audience_gap",
        "rating_tier",
        "is_high_rated",
        "votes_k",
        "streaming_platform",
        "synopsis",
    ]
    export_df = cleaned_df[[col for col in export_cols if col in cleaned_df.columns]]

    if output_csv_path is not None:
        out_path = Path(output_csv_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        export_df.to_csv(out_path, index=False)

    missing_after = {col: int(export_df[col].isna().sum()) for col in export_df.columns}

    report: dict[str, Any] = {
        "raw_row_count": int(len(raw_df)),
        "cleaned_row_count": int(len(cleaned_df)),
        "duplicate_title_year_found": dup_title_year,
        "rows_removed": rows_removed,
        "missing_values_before": missing_before,
        "missing_values_after": missing_after,
        "cleaning_steps_applied": [
            "Removed duplicate movie_id and (title, release_year) entries",
            "Imputed missing director ('Unknown'), mpaa_rating ('NR'), and streaming_platform ('Other')",
            "Imputed missing budget_musd, runtime_min, votes_k, and rotten_tomatoes_pct with dataset medians",
            "Standardized streaming-only missing box_office_musd to 0.0 with a has_box_office indicator flag",
            "Engineered decade, primary_genre, genre_count, roi_ratio, critic_audience_gap, rating_tier, and is_high_rated",
        ],
    }

    if report_path is not None:
        rep_path = Path(report_path)
        rep_path.parent.mkdir(parents=True, exist_ok=True)
        rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return cleaned_df, report
