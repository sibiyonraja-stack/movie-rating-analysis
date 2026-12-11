"""Data loading, filtering, and KPI helpers for Movie Rating Analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

DEFAULT_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "movie_ratings.csv"


def _split_genres(value: object) -> list[str]:
    if pd.isna(value):
        return ["Uncategorized"]
    parts = [part.strip() for part in str(value).split(",") if part.strip()]
    return parts if parts else ["Uncategorized"]


def _classify_rating_tier(score: float) -> str:
    if pd.isna(score):
        return "Unrated"
    if score >= 8.0:
        return "Acclaimed (8.0+)"
    if score >= 7.0:
        return "Solid (7.0–7.9)"
    if score >= 5.5:
        return "Mixed (5.5–6.9)"
    return "Low (<5.5)"


def load_movie_data(csv_path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load and normalize the movie ratings dataset."""
    df = pd.read_csv(csv_path)

    for col, fallback in (
        ("title", "Untitled"),
        ("genre", "Uncategorized"),
        ("director", "Unknown"),
        ("mpaa_rating", "NR"),
        ("streaming_platform", "Other"),
        ("synopsis", ""),
    ):
        if col in df.columns:
            df[col] = df[col].fillna(fallback).astype(str).str.strip()
            df.loc[df[col] == "", col] = fallback

    numeric_cols = (
        "release_year",
        "runtime_min",
        "budget_musd",
        "box_office_musd",
        "imdb_rating",
        "rotten_tomatoes_pct",
        "votes_k",
    )
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["release_year"] = df["release_year"].astype("Int64")
    df["decade"] = (df["release_year"] // 10) * 10
    df["genres_list"] = df["genre"].apply(_split_genres)
    df["primary_genre"] = df["genres_list"].apply(lambda items: items[0])
    df["rating_tier"] = df["imdb_rating"].apply(_classify_rating_tier)
    df["is_high_rated"] = df["imdb_rating"].fillna(0.0) >= 7.5

    return df


def explode_genre_counts(df: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """Return top N genres by movie count along with mean IMDb rating."""
    if df.empty or "genres_list" not in df.columns:
        return pd.DataFrame(columns=["genre", "count", "avg_imdb"])

    exploded = df[["genres_list", "imdb_rating"]].explode("genres_list").rename(columns={"genres_list": "genre"})
    exploded = exploded[exploded["genre"] != "Uncategorized"]
    if exploded.empty:
        return pd.DataFrame(columns=["genre", "count", "avg_imdb"])

    summary = (
        exploded.groupby("genre", as_index=False)
        .agg(count=("imdb_rating", "size"), avg_imdb=("imdb_rating", "mean"))
        .sort_values(by=["count", "avg_imdb"], ascending=[False, False])
        .head(top_n)
    )
    summary["avg_imdb"] = summary["avg_imdb"].round(2)
    return summary


def get_unique_genres(df: pd.DataFrame) -> list[str]:
    if df.empty or "genres_list" not in df.columns:
        return []
    return sorted({g for items in df["genres_list"] for g in items if g != "Uncategorized"})


def filter_movie_data(
    df: pd.DataFrame,
    year_range: tuple[int, int] | None = None,
    mpaa_ratings: Iterable[str] | None = None,
    genres: Iterable[str] | None = None,
    platforms: Iterable[str] | None = None,
    min_imdb: float = 0.0,
    search_query: str = "",
) -> pd.DataFrame:
    """Filter movie catalog based on interactive dashboard controls."""
    filtered = df.copy()

    if year_range is not None:
        start_y, end_y = year_range
        filtered = filtered[
            filtered["release_year"].notna()
            & (filtered["release_year"] >= start_y)
            & (filtered["release_year"] <= end_y)
        ]

    if mpaa_ratings:
        selected_mpaa = set(mpaa_ratings)
        filtered = filtered[filtered["mpaa_rating"].isin(selected_mpaa)]

    if genres:
        selected_genres = set(genres)
        filtered = filtered[
            filtered["genres_list"].apply(lambda items: bool(selected_genres.intersection(items)))
        ]

    if platforms:
        selected_platforms = set(platforms)
        filtered = filtered[filtered["streaming_platform"].isin(selected_platforms)]

    if min_imdb > 0.0:
        filtered = filtered[filtered["imdb_rating"].fillna(0.0) >= min_imdb]

    query = search_query.strip().lower()
    if query:
        mask = pd.Series(False, index=filtered.index)
        for col in ("title", "director", "genre", "synopsis"):
            if col in filtered.columns:
                mask = mask | filtered[col].str.lower().str.contains(query, regex=False, na=False)
        filtered = filtered[mask]

    return filtered


def compute_kpis(df: pd.DataFrame) -> dict[str, object]:
    """Compute top-level KPI metrics for the filtered movie selection."""
    total_movies = int(len(df))
    if total_movies == 0:
        return {
            "total_movies": 0,
            "avg_imdb": None,
            "median_rt": None,
            "median_box_office": None,
            "high_rated_pct": 0.0,
        }

    avg_imdb = round(float(df["imdb_rating"].dropna().mean()), 2) if df["imdb_rating"].notna().any() else None
    median_rt = (
        round(float(df["rotten_tomatoes_pct"].dropna().median()), 1)
        if df["rotten_tomatoes_pct"].notna().any()
        else None
    )
    valid_bo = df["box_office_musd"].dropna()
    valid_bo = valid_bo[valid_bo > 0]
    median_bo = round(float(valid_bo.median()), 1) if not valid_bo.empty else None
    high_rated_pct = round(100.0 * float(df["is_high_rated"].mean()), 1)

    return {
        "total_movies": total_movies,
        "avg_imdb": avg_imdb,
        "median_rt": median_rt,
        "median_box_office": median_bo,
        "high_rated_pct": high_rated_pct,
    }
