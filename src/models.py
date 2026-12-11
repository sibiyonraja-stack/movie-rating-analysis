"""Leak-free ML prediction models for Movie Rating Analysis (NumPy + Pandas)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_EVAL_PATH = PROJECT_ROOT / "outputs" / "model_evaluation.json"

GENRE_FEATURES = [
    "Drama",
    "Action",
    "Adventure",
    "Comedy",
    "Sci-Fi",
    "Thriller",
    "Crime",
    "Animation",
    "Fantasy",
    "Romance",
    "Mystery",
    "Biography",
]


@dataclass
class LogisticRegressionModel:
    weights: np.ndarray
    bias: float
    feature_names: list[str]
    mean: np.ndarray
    std: np.ndarray

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        z = np.clip(((X - self.mean) / self.std) @ self.weights + self.bias, -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-z))

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(int)


@dataclass
class NaiveBayesModel:
    class_priors: np.ndarray
    feature_means: np.ndarray
    feature_vars: np.ndarray
    feature_names: list[str]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        log_probs = []
        for cls_idx in (0, 1):
            mean = self.feature_means[cls_idx]
            var = self.feature_vars[cls_idx]
            prior = np.log(self.class_priors[cls_idx] + 1e-12)
            likelihood = -0.5 * np.sum(np.log(2.0 * np.pi * var) + ((X - mean) ** 2) / var, axis=1)
            log_probs.append(prior + likelihood)
        stacked = np.vstack(log_probs).T
        stacked -= np.max(stacked, axis=1, keepdims=True)
        exp_scores = np.exp(stacked)
        return (exp_scores / np.sum(exp_scores, axis=1, keepdims=True))[:, 1]

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(int)


@dataclass
class RidgeRegressionModel:
    weights: np.ndarray
    bias: float
    feature_names: list[str]
    mean: np.ndarray
    std: np.ndarray

    def predict(self, X: np.ndarray) -> np.ndarray:
        return ((X - self.mean) / self.std) @ self.weights + self.bias


def build_feature_matrix(
    df: pd.DataFrame,
    top_mpaa: list[str] | None = None,
    top_platforms: list[str] | None = None,
) -> tuple[np.ndarray, list[str], dict[str, list[str]]]:
    """Build leak-free features excluding IMDb rating, Rotten Tomatoes, and rating tiers."""
    if top_mpaa is None:
        top_mpaa = ["PG-13", "R", "PG", "G"]
    if top_platforms is None:
        top_platforms = df["streaming_platform"].value_counts().head(5).index.tolist()

    features = pd.DataFrame(index=df.index)
    features["release_year"] = pd.to_numeric(df["release_year"], errors="coerce").fillna(2018).astype(float)
    features["runtime_min"] = pd.to_numeric(df["runtime_min"], errors="coerce").fillna(120.0).astype(float)
    features["budget_musd"] = pd.to_numeric(df["budget_musd"], errors="coerce").fillna(75.0).astype(float)
    features["log_votes_k"] = np.log1p(pd.to_numeric(df["votes_k"], errors="coerce").fillna(250.0).clip(lower=0.0))
    features["genre_count"] = df["genres_list"].apply(len).astype(float)

    for mpaa in top_mpaa:
        features[f"mpaa_{mpaa}"] = (df["mpaa_rating"] == mpaa).astype(float)

    for plat in top_platforms:
        features[f"platform_{plat}"] = (df["streaming_platform"] == plat).astype(float)

    for genre_name in GENRE_FEATURES:
        features[f"genre_{genre_name}"] = df["genres_list"].apply(lambda items: float(genre_name in items))

    return (
        features.to_numpy(dtype=float),
        list(features.columns),
        {"top_mpaa": top_mpaa, "top_platforms": top_platforms},
    )


def _stratified_split(y: np.ndarray, test_ratio: float = 0.2, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    train_parts, test_parts = [], []
    for cls in np.unique(y):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        n_test = max(1, int(round(len(idx) * test_ratio)))
        test_parts.append(idx[:n_test])
        train_parts.append(idx[n_test:])
    train_idx = np.concatenate(train_parts)
    test_idx = np.concatenate(test_parts)
    rng.shuffle(train_idx)
    rng.shuffle(test_idx)
    return train_idx, test_idx


def _fit_logistic_regression(
    X_train: np.ndarray,
    y_train: np.ndarray,
    feature_names: list[str],
    lr: float = 0.08,
    epochs: int = 1200,
    l2_reg: float = 0.08,
) -> LogisticRegressionModel:
    mean = X_train.mean(axis=0)
    std = np.where(X_train.std(axis=0) < 1e-6, 1.0, X_train.std(axis=0))
    X_norm = (X_train - mean) / std
    n_samples, n_features = X_norm.shape
    weights = np.zeros(n_features, dtype=float)
    bias = 0.0

    for _ in range(epochs):
        logits = np.clip(X_norm @ weights + bias, -30.0, 30.0)
        preds = 1.0 / (1.0 + np.exp(-logits))
        error = preds - y_train
        weights -= lr * ((X_norm.T @ error) / n_samples + l2_reg * weights / n_samples)
        bias -= lr * float(np.mean(error))

    return LogisticRegressionModel(weights=weights, bias=bias, feature_names=feature_names, mean=mean, std=std)


def _fit_naive_bayes(X_train: np.ndarray, y_train: np.ndarray, feature_names: list[str]) -> NaiveBayesModel:
    priors = np.array([np.mean(y_train == 0), np.mean(y_train == 1)], dtype=float)
    means = np.vstack([X_train[y_train == 0].mean(axis=0), X_train[y_train == 1].mean(axis=0)])
    vars_ = np.vstack([X_train[y_train == 0].var(axis=0), X_train[y_train == 1].var(axis=0)]) + 1e-2
    return NaiveBayesModel(class_priors=priors, feature_means=means, feature_vars=vars_, feature_names=feature_names)


def _fit_ridge_regression(
    X_train: np.ndarray,
    y_train: np.ndarray,
    feature_names: list[str],
    alpha: float = 10.0,
) -> RidgeRegressionModel:
    mean = X_train.mean(axis=0)
    std = np.where(X_train.std(axis=0) < 1e-6, 1.0, X_train.std(axis=0))
    X_norm = (X_train - mean) / std
    y_mean = float(y_train.mean())
    weights = np.linalg.solve(X_norm.T @ X_norm + alpha * np.eye(X_norm.shape[1]), X_norm.T @ (y_train - y_mean))
    return RidgeRegressionModel(weights=weights, bias=y_mean, feature_names=feature_names, mean=mean, std=std)


def _classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    total = max(1, len(y_true))
    accuracy = round((tp + tn) / total, 4)
    precision = round(tp / max(1, tp + fp), 4)
    recall = round(tp / max(1, tp + fn), 4)
    f1 = round(2 * precision * recall / max(1e-9, precision + recall), 4) if (precision + recall) else 0.0
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    residuals = y_true - y_pred
    mae = float(np.mean(np.abs(residuals)))
    rmse = float(np.sqrt(np.mean(residuals ** 2)))
    ss_res = float(np.sum(residuals ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-9 else 0.0
    return {"mae_rating": round(mae, 3), "rmse_rating": round(rmse, 3), "r2_score": round(r2, 4)}


def train_and_evaluate_models(
    df: pd.DataFrame,
    output_path: str | Path | None = MODEL_EVAL_PATH,
    seed: int = 42,
) -> dict[str, Any]:
    """Train High-Rated Movie Classifier and Numeric IMDb Rating Ridge Regressor."""
    model_df = df.dropna(subset=["imdb_rating"]).reset_index(drop=True)
    X, feature_names, feat_meta = build_feature_matrix(model_df)
    y_cls = (model_df["imdb_rating"] >= 7.5).astype(int).to_numpy()
    y_reg = model_df["imdb_rating"].astype(float).to_numpy()

    train_idx, test_idx = _stratified_split(y_cls, test_ratio=0.2, seed=seed)
    X_train, X_test = X[train_idx], X[test_idx]
    y_train_cls, y_test_cls = y_cls[train_idx], y_cls[test_idx]
    y_train_reg, y_test_reg = y_reg[train_idx], y_reg[test_idx]

    logreg = _fit_logistic_regression(X_train, y_train_cls, feature_names)
    nb = _fit_naive_bayes(X_train, y_train_cls, feature_names)
    ridge = _fit_ridge_regression(X_train, y_train_reg, feature_names, alpha=12.0)

    logreg_metrics = _classification_metrics(y_test_cls, logreg.predict(X_test))
    nb_metrics = _classification_metrics(y_test_cls, nb.predict(X_test))
    reg_preds = np.clip(ridge.predict(X_test), 1.0, 9.8)
    ridge_metrics = _regression_metrics(y_test_reg, reg_preds)
    baseline_metrics = _regression_metrics(y_test_reg, np.full_like(y_test_reg, float(y_train_reg.mean())))

    feature_importance = sorted(
        [
            {"feature": name, "weight": round(float(w), 4), "abs_weight": round(abs(float(w)), 4)}
            for name, w in zip(feature_names, logreg.weights)
        ],
        key=lambda row: row["abs_weight"],
        reverse=True,
    )

    evaluation_summary: dict[str, Any] = {
        "classification_task": {
            "target": "High-Rated Movie (1 = IMDb >= 7.5, 0 = IMDb < 7.5)",
            "train_samples": int(len(train_idx)),
            "test_samples": int(len(test_idx)),
            "features_used": feature_names,
            "logistic_regression": logreg_metrics,
            "naive_bayes": nb_metrics,
            "top_feature_weights": feature_importance[:12],
        },
        "regression_task": {
            "target": "IMDb Rating (1.0 - 10.0)",
            "train_samples": int(len(train_idx)),
            "test_samples": int(len(test_idx)),
            "ridge_regression": ridge_metrics,
            "mean_baseline": baseline_metrics,
            "sample_predictions": [
                {
                    "title": str(model_df.iloc[idx]["title"]),
                    "actual_imdb": round(float(y_reg[idx]), 2),
                    "predicted_imdb": round(float(pred), 2),
                }
                for idx, pred in zip(test_idx[:8], reg_preds[:8])
            ],
        },
    }

    if output_path is not None:
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(evaluation_summary, indent=2), encoding="utf-8")

    return {
        "evaluation": evaluation_summary,
        "logistic_regression": logreg,
        "naive_bayes": nb,
        "ridge_regression": ridge,
        "feature_metadata": feat_meta,
    }


def predict_single_movie(
    model_bundle: dict[str, Any],
    release_year: int,
    runtime_min: int,
    budget_musd: float,
    votes_k: float,
    mpaa_rating: str,
    streaming_platform: str,
    genres: list[str],
) -> dict[str, Any]:
    """Predict High-Rated status and expected IMDb rating from movie metadata."""
    logreg: LogisticRegressionModel = model_bundle["logistic_regression"]
    ridge: RidgeRegressionModel = model_bundle["ridge_regression"]
    meta = model_bundle["feature_metadata"]

    selected_genres = set(genres)
    row_values: list[float] = [
        float(release_year),
        float(runtime_min),
        float(budget_musd),
        float(np.log1p(max(0.0, votes_k))),
        float(max(1, len(selected_genres))),
    ]
    for mpaa in meta["top_mpaa"]:
        row_values.append(1.0 if mpaa_rating == mpaa else 0.0)
    for plat in meta["top_platforms"]:
        row_values.append(1.0 if streaming_platform == plat else 0.0)
    for genre_name in GENRE_FEATURES:
        row_values.append(1.0 if genre_name in selected_genres else 0.0)

    X_row = np.array([row_values], dtype=float)
    prob_high = float(logreg.predict_proba(X_row)[0])
    predicted_imdb = float(np.clip(ridge.predict(X_row)[0], 2.0, 9.5))

    return {
        "predicted_class": "High-Rated (7.5+)" if prob_high >= 0.5 else "Standard (<7.5)",
        "probability_high_rated": round(prob_high, 4),
        "predicted_imdb_rating": round(predicted_imdb, 2),
    }
