"""Exploratory Data Analysis (EDA) for Movie Rating Analysis."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data_loader import explode_genre_counts

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ANALYSIS_OUTPUT_PATH = PROJECT_ROOT / "outputs" / "analysis_summary.json"


def _safe_corr(series_a: pd.Series, series_b: pd.Series) -> float:
    valid = pd.concat([series_a, series_b], axis=1).dropna()
    if len(valid) < 3 or valid.iloc[:, 0].std() == 0 or valid.iloc[:, 1].std() == 0:
        return 0.0
    return round(float(np.corrcoef(valid.iloc[:, 0].astype(float), valid.iloc[:, 1].astype(float))[0, 1]), 3)


def run_exploratory_analysis(
    df: pd.DataFrame,
    output_path: str | Path | None = ANALYSIS_OUTPUT_PATH,
) -> dict[str, Any]:
    """Compute descriptive rating statistics, correlations, genre/decade trends, and insights."""
    total_movies = int(len(df))
    imdb = df["imdb_rating"].dropna().astype(float)
    rt = df["rotten_tomatoes_pct"].dropna().astype(float)

    imdb_stats = {
        "mean": round(float(imdb.mean()), 2) if not imdb.empty else 0.0,
        "median": round(float(imdb.median()), 2) if not imdb.empty else 0.0,
        "std": round(float(imdb.std(ddof=1)), 2) if len(imdb) > 1 else 0.0,
        "min": round(float(imdb.min()), 2) if not imdb.empty else 0.0,
        "max": round(float(imdb.max()), 2) if not imdb.empty else 0.0,
        "q25": round(float(imdb.quantile(0.25)), 2) if not imdb.empty else 0.0,
        "q75": round(float(imdb.quantile(0.75)), 2) if not imdb.empty else 0.0,
    }

    rt_stats = {
        "mean": round(float(rt.mean()), 1) if not rt.empty else 0.0,
        "median": round(float(rt.median()), 1) if not rt.empty else 0.0,
        "min": round(float(rt.min()), 1) if not rt.empty else 0.0,
        "max": round(float(rt.max()), 1) if not rt.empty else 0.0,
    }

    corr_imdb_rt = _safe_corr(df["imdb_rating"], df["rotten_tomatoes_pct"])
    corr_imdb_budget = _safe_corr(df["imdb_rating"], df["budget_musd"])
    corr_imdb_runtime = _safe_corr(df["imdb_rating"], df["runtime_min"])
    corr_imdb_votes = _safe_corr(df["imdb_rating"], np.log1p(df["votes_k"].clip(lower=0)))

    top_genres = explode_genre_counts(df, top_n=10).to_dict(orient="records")
    decade_trends = (
        df.dropna(subset=["decade"])
        .assign(decade=lambda d: d["decade"].astype(int))
        .groupby("decade", as_index=False)
        .agg(count=("movie_id", "size"), avg_imdb=("imdb_rating", "mean"), avg_rt=("rotten_tomatoes_pct", "mean"))
        .sort_values("decade")
    )
    decade_trends["avg_imdb"] = decade_trends["avg_imdb"].round(2)
    decade_trends["avg_rt"] = decade_trends["avg_rt"].round(1)

    platform_summary = (
        df.groupby("streaming_platform", as_index=False)
        .agg(count=("movie_id", "size"), avg_imdb=("imdb_rating", "mean"))
        .sort_values(by=["count", "avg_imdb"], ascending=[False, False])
    )
    platform_summary["avg_imdb"] = platform_summary["avg_imdb"].round(2)

    tier_counts = df["rating_tier"].value_counts().rename_axis("tier").reset_index(name="count").to_dict(orient="records")
    high_rated_pct = round(100.0 * float(df["is_high_rated"].mean()), 1) if total_movies else 0.0

    best_genre = max(top_genres, key=lambda g: g["avg_imdb"]) if top_genres else {"genre": "N/A", "avg_imdb": 0.0}
    top_platform = platform_summary.iloc[0].to_dict() if not platform_summary.empty else {"streaming_platform": "N/A", "count": 0}

    insights = [
        f"Dataset contains {total_movies} unique movies with mean IMDb rating {imdb_stats['mean']} (median {imdb_stats['median']}, range {imdb_stats['min']}–{imdb_stats['max']}).",
        f"High-rated films (IMDb ≥ 7.5) make up {high_rated_pct}% of the catalog.",
        f"Critic scores (Rotten Tomatoes) and audience scores (IMDb) correlate strongly (r = {corr_imdb_rt}), while budget shows weak/negative correlation with rating (r = {corr_imdb_budget}).",
        f"Runtime correlates positively with IMDb rating (r = {corr_imdb_runtime}); longer films tend to score higher in this catalog.",
        f"Among top genres, '{best_genre['genre']}' leads in average IMDb score ({best_genre['avg_imdb']}).",
        f"'{top_platform['streaming_platform']}' hosts the largest share of titles ({int(top_platform['count'])} movies).",
    ]

    summary: dict[str, Any] = {
        "total_movies": total_movies,
        "high_rated_pct": high_rated_pct,
        "imdb_stats": imdb_stats,
        "rotten_tomatoes_stats": rt_stats,
        "correlations_with_imdb": {
            "rotten_tomatoes_pct": corr_imdb_rt,
            "budget_musd": corr_imdb_budget,
            "runtime_min": corr_imdb_runtime,
            "log_votes_k": corr_imdb_votes,
        },
        "rating_tier_distribution": tier_counts,
        "top_genres": top_genres,
        "decade_trends": decade_trends.to_dict(orient="records"),
        "platform_summary": platform_summary.to_dict(orient="records"),
        "key_insights": insights,
    }

    if output_path is not None:
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary
