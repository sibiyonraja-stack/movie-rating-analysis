# Movie Rating Analysis, Visualization & Prediction Models

An end-to-end **Data Science & Analytics** project analyzing **IMDb** and **Rotten Tomatoes** movie ratings across **Data Cleaning**, **Exploratory Data Analysis (EDA)**, **Graphs & Charts**, **Prediction Models**, and an interactive **Streamlit Dashboard**.

## Deliverable Checklist

- **Data Cleaning**: Deduplication (`1` duplicate removed -> `121` unique films), categorical & median numerical imputation (`director`, `budget_musd`, `rotten_tomatoes_pct`), streaming-only box office flag, and engineered features (`decade`, `roi_ratio`, `critic_audience_gap`, `rating_tier`, `is_high_rated`) saved to `data/movie_ratings_cleaned.csv` + `outputs/cleaning_report.json`.
- **Analysis**: Statistical profiling of IMDb & Rotten Tomatoes distributions, critic-audience correlation, decade trends, genre averages, and streaming platform performance saved to `outputs/analysis_summary.json`.
- **Visualization**: 8 high-resolution PNG charts in `outputs/charts/` plus interactive Altair charts in the dashboard.
- **Prediction Models**:
  - **High-Rated Movie Classification (`IMDb ≥ 7.5`)**: Leak-free Logistic Regression (`79.2%` test accuracy) and Naive Bayes (`83.3%` test accuracy), excluding all rating columns from predictors.
  - **Numeric IMDb Rating Prediction**: Closed-form Ridge Regression (`MAE: 0.494`, `R²: 0.7931`), saved to `outputs/model_evaluation.json`.
- **Dashboard Creation**: 4-tab Streamlit web app (`app.py`) with sidebar filters, interactive live rating predictor, and downloadable cleaned CSV.
- **Notebook & Output Screenshots**: `notebooks/movie_rating_analysis_and_modeling.ipynb` and summary snapshots in `outputs/screenshots/`.

## Output Previews

![Dashboard Overview](outputs/screenshots/dashboard_overview.png)
![Data Cleaning and EDA Summary](outputs/screenshots/eda_analysis_summary.png)
![Prediction Models Evaluation](outputs/screenshots/prediction_models_output.png)

## Project Structure

```text
movie-rating-analysis/
├── .streamlit/
│   └── config.toml                          # IMDb-gold dark theme
├── data/
│   ├── movie_ratings.csv                    # Raw dataset (122 rows with duplicate/missing test cases)
│   └── movie_ratings_cleaned.csv            # Cleaned & enriched dataset (121 unique movies)
├── notebooks/
│   └── movie_rating_analysis_and_modeling.ipynb
├── outputs/
│   ├── charts/                              # 8 exported PNG visualizations
│   ├── screenshots/                         # Dashboard, EDA, and ML output snapshots
│   ├── analysis_summary.json                # Computed EDA & correlation stats
│   ├── cleaning_report.json                 # Before/after data quality audit
│   └── model_evaluation.json                # Classification & regression metrics
├── src/
│   ├── data_loader.py                       # Loading, filtering, genre splitting, KPIs
│   ├── cleaning.py                          # Deduplication, imputation & feature engineering
│   ├── analysis.py                          # Statistical EDA & insight extraction
│   ├── models.py                            # Logistic Regression, Naive Bayes & Ridge models
│   ├── chart_exporter.py                    # PNG chart & summary screenshot generator
│   └── run_pipeline.py                      # End-to-end CLI runner
├── tests/
│   └── test_movie_ratings.py                # Automated unit tests
├── app.py                                   # Interactive multi-tab Streamlit dashboard
└── requirements.txt
```

## Quick Start

1. Install dependencies (if needed):

   ```bash
   pip install -r requirements.txt
   ```

2. Run the full analytics pipeline (cleaning + EDA + models + charts + screenshots):

   ```bash
   python -m src.run_pipeline
   ```

3. Launch the interactive dashboard:

   ```bash
   streamlit run app.py
   ```

4. Run unit tests:

   ```bash
   python -m unittest discover -s tests -v
   ```
