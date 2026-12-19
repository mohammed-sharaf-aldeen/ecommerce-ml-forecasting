![E-commerce ML Forecasting](docs/social-preview.png)

# E-commerce ML Forecasting

## Overview

A compact, reproducible ML portfolio project that turns synthetic e-commerce data into demand forecasts, item recommendations, and review-sentiment signals. The repository contains four executable Jupyter notebooks and reusable Python modules for data generation, feature engineering, modeling, evaluation, and plotting.

## Business Problem

E-commerce teams need to anticipate category-level demand, surface relevant products, and understand customer sentiment without waiting for delayed business reports. This project demonstrates a practical workflow for:

- forecasting daily category demand with chronological validation,
- ranking unseen products from customer interaction history,
- scoring review sentiment with a pretrained NLP model.

## Architecture / Workflow

![Architecture / Workflow](docs/architecture.png)

The pipeline uses synthetic daily sales, orders, and review data; applies leakage-aware feature engineering; compares time-series and ML models; evaluates them with task-specific metrics; and produces demand and inventory-planning signals.

## Modeling Approach & Key Results

### Demand forecasting

- Five categories: Beauty, Books, Electronics, Home, and Sports.
- Last 60 days held out in chronological order.
- Seasonal-naive baseline uses the prior week's observed weekday sales.
- Random Forest uses lag-1, lag-7, lag-14, 7-day and 28-day rolling means, and calendar features.
- Holt-Winters models additive trend and weekly seasonality.
- Evaluation uses MAE, RMSE, and sMAPE; lower is better.

Holt-Winters achieved the lowest MAE, RMSE, and sMAPE for all five generated category series. Its test MAE ranged from **2.857 to 3.396**, RMSE from **4.062 to 5.832**, and sMAPE from **7.588% to 12.060%**. Random Forest also improved on the seasonal-naive baseline. Three-fold expanding-window validation produced mean MAEs of 3.706 (Beauty), 3.715 (Books), 4.285 (Electronics), 3.824 (Home), and 3.415 (Sports).

> This is a one-step rolling test: each test date uses only earlier observations. It is not a fixed-origin 60-day production forecast.

### Recommendations

An item-based collaborative-filtering model pivots ratings into a user-item matrix, computes item-item cosine similarity, and ranks unseen products. Hold-out evaluation hides one rated item per eligible user and reports hit-rate@5:

| Method | Hit-rate@5 |
|---|---:|
| Item-based cosine | 11.26% |
| Popularity baseline | 10.26% |

### Sentiment

The `distilbert-base-uncased-finetuned-sst-2-english` Transformers pipeline runs on CPU. Ratings of 4–5 map to positive and 1–2 to negative; neutral rating-3 reviews are excluded. On 1,214 non-neutral synthetic reviews, the model achieved **100% accuracy**. The synthetic templates make this result unusually strong and it should not be treated as real-world performance.

## Tech Stack

- **Python 3.11+**
- **Pandas** and **NumPy** for data preparation
- **Scikit-learn** for Random Forest, cosine similarity, time-series splitting, and metrics
- **Statsmodels** for Holt-Winters
- **Transformers** and **PyTorch** for DistilBERT sentiment inference
- **Matplotlib** for reporting visuals
- **Jupyter** for notebook workflows
- **pytest** for focused unit tests

## Notebooks

| Notebook | Purpose |
|---|---|
| [`01_eda.ipynb`](notebooks/01_eda.ipynb) | Inspect synthetic sales, orders, and review distributions |
| [`02_forecasting.ipynb`](notebooks/02_forecasting.ipynb) | Build leakage-aware features and compare forecasting models |
| [`03_recommender.ipynb`](notebooks/03_recommender.ipynb) | Evaluate item-based recommendations and inspect examples |
| [`04_sentiment.ipynb`](notebooks/04_sentiment.ipynb) | Run DistilBERT sentiment inference and evaluate outputs |

## How to Run Notebooks

From the repository root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

python src\ecom_ml\generate_data.py
python scripts\run_forecast.py
python scripts\run_recommender.py
python scripts\run_sentiment.py
python -m pytest
```

The first sentiment run downloads the pretrained model and uses CPU inference. Open the notebooks with Jupyter Lab or VS Code:

```powershell
jupyter lab
```

To execute every notebook in place:

```powershell
jupyter nbconvert --to notebook --execute --inplace notebooks\01_eda.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks\02_forecasting.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks\03_recommender.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks\04_sentiment.ipynb
```

Generated CSVs and downloaded model files are ignored by Git. The project uses fixed-seed synthetic data, so all reported results are reproducible but are not evidence of real-market performance.

## License

MIT. See [LICENSE](LICENSE).
