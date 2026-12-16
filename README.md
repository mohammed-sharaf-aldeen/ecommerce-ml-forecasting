# ecommerce-ml-forecasting

A compact, runnable set of examples for daily sales forecasting, item-based product recommendations, and review sentiment classification.

## What it does

- Compares a weekly seasonal-naive forecast, a random forest, and Holt-Winters for five product categories.
- Recommends products from item-item cosine similarity and evaluates recommendations against popularity.
- Runs a pretrained DistilBERT sentiment pipeline on product reviews and compares its output with labels inferred from ratings.

## Data

All data is synthetic and generated locally with a fixed seed. The generator creates two years of daily sales for five categories, 2,000 customers, 20,000 orders, and 1,500 short English reviews. The sales include trend, weekly and yearly seasonal patterns, promotional spikes, and noise. Review text is template-based and intentionally simple.

The results demonstrate methods on generated data; they are not evidence of real market performance. Generated CSVs are not committed.

## Approach

### Forecasting

Each category is forecast with the last 60 days held out in chronological order. The baseline uses the observed sales from the same weekday in the previous week. The random forest uses lagged sales, rolling means, and calendar features; its hyperparameters are evaluated with three expanding-window `TimeSeriesSplit` folds. Holt-Winters models weekly seasonality. These are one-step-ahead test predictions: each date's lags can use earlier observed dates, never that date's target. This is a rolling evaluation, not a 60-day forecast made once without new observations.

### Recommendations

The ratings are pivoted into a user-item matrix; cosine similarity between item columns provides recommendation scores. Hold-out evaluation hides one rated item for each eligible user and reports hit-rate@5 beside a popularity baseline. New users and products have no interaction history, so cold-start recommendations are not addressed.

### Sentiment

The `distilbert-base-uncased-finetuned-sst-2-english` Transformers pipeline runs on CPU. Ratings of 4–5 map to positive, ratings of 1–2 to negative, and neutral rating-3 reviews are excluded from accuracy and the confusion matrix. The model score is shown as signed confidence when aggregating results by category and month. On first run, Transformers downloads roughly 250 MB of model files. Reviews are synthetic and easier to classify than real customer feedback.

## Results

The figures and metrics below are created by the commands in this project. They are results from the synthetic data generated with seed 42. The forecasting table contains MAE, RMSE, and sMAPE for each model and category; lower is better for all three.

### Forecasting metrics

<!-- FORECAST_RESULTS_START -->
| Category | Model | MAE | RMSE | sMAPE (%) |
|---|---|---:|---:|---:|
| Beauty | Seasonal naive | 4.950 | 6.614 | 15.210 |
| Beauty | Random forest | 3.352 | 4.792 | 10.349 |
| Beauty | Holt-Winters | 2.857 | 4.279 | 8.781 |
| Books | Seasonal naive | 3.967 | 5.070 | 10.394 |
| Books | Random forest | 3.227 | 4.345 | 8.454 |
| Books | Holt-Winters | 2.940 | 4.062 | 7.713 |
| Electronics | Seasonal naive | 5.067 | 7.967 | 11.280 |
| Electronics | Random forest | 3.830 | 6.127 | 8.665 |
| Electronics | Holt-Winters | 3.396 | 5.832 | 7.588 |
| Home | Seasonal naive | 4.933 | 6.135 | 13.790 |
| Home | Random forest | 3.861 | 4.937 | 10.693 |
| Home | Holt-Winters | 3.340 | 4.341 | 9.335 |
| Sports | Seasonal naive | 4.900 | 5.930 | 17.590 |
| Sports | Random forest | 3.481 | 4.300 | 12.474 |
| Sports | Holt-Winters | 3.365 | 4.172 | 12.060 |
<!-- FORECAST_RESULTS_END -->

Holt-Winters has the lowest MAE, RMSE, and sMAPE in each of these five generated category series. The random forest also improves on the seasonal-naive baseline in these test periods. The random-forest three-fold expanding-window validation MAEs were 3.706 (Beauty), 3.715 (Books), 4.285 (Electronics), 3.824 (Home), and 3.415 (Sports).

### Other evaluation results

<!-- OTHER_RESULTS_START -->
| Evaluation | Result |
|---|---:|
| Item-based hit-rate@5 (1,999 held-out users) | 11.26% |
| Popularity hit-rate@5 (same hold-out) | 10.26% |
| Sentiment accuracy (1,214 non-neutral reviews) | 100.00% |

The sentiment confusion matrix (actual rows: negative, positive; predicted columns: negative, positive) was `[[318, 0], [0, 896]]`. This perfect score reflects the simple, synthetic templates, not expected real-review performance.
<!-- OTHER_RESULTS_END -->

### Forecasts and feature importance

![Actual and forecast sales for the 60-day test period](reports/figures/forecast_comparison.png)

![Mean random-forest feature importance across categories](reports/figures/feature_importance.png)

### Review sentiment

![Average sentiment by category and month](reports/figures/sentiment_trends.png)

## How to run

Python 3.11 or newer is required. From the project root, create and activate a virtual environment, then install the dependencies:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Generate the CSV data and run the three analyses:

```powershell
python src\ecom_ml\generate_data.py
python scripts\run_forecast.py
python scripts\run_recommender.py
python scripts\run_sentiment.py
python -m pytest
```

The sentiment command downloads the pretrained model on its first run and uses CPU inference. To execute the notebooks and save cell outputs:

```powershell
jupyter nbconvert --to notebook --execute --inplace notebooks\01_eda.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks\02_forecasting.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks\03_recommender.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks\04_sentiment.ipynb
```

Open the notebooks in Jupyter or VS Code after installing the dependencies. Generated data is written to `data/`, charts and metrics to `reports/`, and none of the generated CSVs or downloaded model files are tracked.

## Project structure

```text
data/                  Generated CSVs (ignored) and .gitkeep
models/                Saved model artifacts (ignored) and .gitkeep
notebooks/             EDA and analysis walkthroughs
reports/figures/       Generated evaluation figures
reports/metrics.json   Metrics from the latest script runs
scripts/               Forecast, recommender, and sentiment entry points
src/ecom_ml/           Data generation, features, models, and metrics
tests/                 Fast offline unit tests
```

## Limitations

- Synthetic patterns and template reviews do not represent real customer behavior, seasonality, or language.
- Forecasting uses a one-step rolling test, not a fixed-origin 60-day production forecast.
- Recommendations do not solve cold-start for users or products.
- Sentiment predictions are model outputs, not validated ground truth; neutral reviews are omitted from accuracy.
- The project is an educational example, not production-ready software.

## License

MIT. See [LICENSE](LICENSE).
