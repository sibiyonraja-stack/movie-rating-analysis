"""Unit tests for Movie Rating Analysis cleaning, EDA, filtering, and ML models."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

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
from src.models import predict_single_movie, train_and_evaluate_models


class TestMovieRatingAnalysis(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw_df = load_movie_data(DEFAULT_DATA_PATH)
        cls.cleaned_df, cls.cleaning_report = audit_and_clean_movie_data(
            DEFAULT_DATA_PATH, output_csv_path=None, report_path=None
        )
        cls.model_bundle = train_and_evaluate_models(cls.cleaned_df, output_path=None)

    def test_cleaning_removes_duplicate_and_fills_missing_values(self) -> None:
        self.assertGreaterEqual(self.cleaning_report["rows_removed"], 1)
        self.assertEqual(self.cleaning_report["missing_values_after"]["director"], 0)
        self.assertEqual(self.cleaning_report["missing_values_after"]["budget_musd"], 0)
        self.assertEqual(self.cleaning_report["missing_values_after"]["rotten_tomatoes_pct"], 0)

    def test_exploratory_analysis_outputs_valid_stats(self) -> None:
        summary = run_exploratory_analysis(self.cleaned_df, output_path=None)
        self.assertEqual(summary["total_movies"], len(self.cleaned_df))
        self.assertGreater(summary["correlations_with_imdb"]["rotten_tomatoes_pct"], 0.5)
        self.assertGreaterEqual(len(summary["key_insights"]), 4)

    def test_models_train_and_predict_cleanly(self) -> None:
        eval_data = self.model_bundle["evaluation"]
        self.assertGreaterEqual(eval_data["classification_task"]["logistic_regression"]["accuracy"], 0.7)
        self.assertGreaterEqual(eval_data["classification_task"]["naive_bayes"]["accuracy"], 0.7)

        pred = predict_single_movie(
            self.model_bundle,
            release_year=2024,
            runtime_min=150,
            budget_musd=80.0,
            votes_k=700.0,
            mpaa_rating="R",
            streaming_platform="Max",
            genres=["Drama", "Sci-Fi"],
        )
        self.assertIn(pred["predicted_class"], ("High-Rated (7.5+)", "Standard (<7.5)"))
        self.assertGreaterEqual(pred["predicted_imdb_rating"], 2.0)

    def test_filter_and_kpi_helpers(self) -> None:
        filtered = filter_movie_data(self.cleaned_df, genres=["Sci-Fi"], min_imdb=8.5, search_query="inception")
        self.assertEqual(len(filtered), 1)
        self.assertEqual(filtered.iloc[0]["title"], "Inception")

        kpis = compute_kpis(self.cleaned_df)
        self.assertEqual(kpis["total_movies"], len(self.cleaned_df))
        self.assertIsNotNone(kpis["avg_imdb"])

        empty_kpis = compute_kpis(self.cleaned_df.iloc[0:0])
        self.assertEqual(empty_kpis["total_movies"], 0)
        self.assertIsNone(empty_kpis["avg_imdb"])

    def test_genre_helpers(self) -> None:
        top_genres = explode_genre_counts(self.cleaned_df, top_n=5)
        self.assertEqual(len(top_genres), 5)
        all_genres = get_unique_genres(self.cleaned_df)
        self.assertEqual(all_genres, sorted(all_genres))


if __name__ == "__main__":
    unittest.main()
