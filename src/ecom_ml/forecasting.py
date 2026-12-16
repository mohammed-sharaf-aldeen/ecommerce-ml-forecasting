"""Baseline, random-forest, and Holt-Winters forecasting workflows."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from ecom_ml.evaluate import mae, regression_metrics
from ecom_ml.features import create_features


def forecast_category(sales, test_days=60):
    """Fit models before the holdout and make one-step predictions in the test."""
    sales = sales.sort_index().astype(float)
    if pd.infer_freq(sales.index) != "D":
        raise ValueError("sales must contain one observation per calendar day")
    sales.index = pd.DatetimeIndex(sales.index, freq="D")
    if len(sales) <= test_days + 28:
        raise ValueError("sales must contain more than test_days + 28 observations")
    cutoff = len(sales) - test_days
    test = sales.iloc[cutoff:]
    features = create_features(sales)
    x_train = features.loc[features.index < test.index[0]]
    y_train = sales.loc[x_train.index]
    x_test = features.loc[test.index]

    model = RandomForestRegressor(
        n_estimators=200,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    cv_scores = []
    splitter = TimeSeriesSplit(n_splits=3)
    for train_indices, validation_indices in splitter.split(x_train):
        cv_model = RandomForestRegressor(
            n_estimators=100,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        )
        cv_model.fit(x_train.iloc[train_indices], y_train.iloc[train_indices])
        cv_scores.append(
            mae(y_train.iloc[validation_indices], cv_model.predict(x_train.iloc[validation_indices]))
        )
    model.fit(x_train, y_train)
    ml_prediction = pd.Series(model.predict(x_test), index=test.index).clip(lower=0)

    baseline_prediction = sales.shift(7).loc[test.index]
    statistical_values = []
    for position in range(len(test)):
        observed = sales.iloc[: cutoff + position]
        statistical_model = ExponentialSmoothing(
            observed,
            trend="add",
            seasonal="add",
            seasonal_periods=7,
            initialization_method="estimated",
        ).fit(optimized=True)
        statistical_values.append(
            max(0, float(statistical_model.forecast(1).iloc[0]))
        )
    statistical_prediction = pd.Series(statistical_values, index=test.index)
    predictions = {
        "seasonal_naive": baseline_prediction,
        "random_forest": ml_prediction,
        "holt_winters": statistical_prediction,
    }
    metrics = {
        name: regression_metrics(test, prediction)
        for name, prediction in predictions.items()
    }
    return {
        "actual": test,
        "predictions": predictions,
        "metrics": metrics,
        "cv_mae": float(np.mean(cv_scores)),
        "feature_importance": pd.Series(model.feature_importances_, index=x_train.columns),
    }


def run_forecasting(daily_sales, test_days=60):
    """Forecast each category and return per-category outputs and metric rows."""
    daily_sales = daily_sales.copy()
    daily_sales["date"] = pd.to_datetime(daily_sales["date"])
    results = {}
    metric_rows = []
    for category, frame in daily_sales.groupby("category", sort=True):
        sales = frame.set_index("date")["units_sold"].sort_index()
        result = forecast_category(sales, test_days=test_days)
        results[category] = result
        for model_name, scores in result["metrics"].items():
            metric_rows.append(
                {"category": category, "model": model_name, **scores}
            )
    return results, pd.DataFrame(metric_rows)


def save_forecast_plots(results, output_dir="reports/figures"):
    """Save actual-versus-predicted series and mean feature importance charts."""
    from pathlib import Path

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(len(results), 1, figsize=(11, 2.8 * len(results)), sharex=True)
    if len(results) == 1:
        axes = [axes]
    colors = {"seasonal_naive": "#777777", "random_forest": "#2474b5", "holt_winters": "#e28e2c"}
    for axis, (category, result) in zip(axes, results.items()):
        result["actual"].plot(ax=axis, color="black", linewidth=1.5, label="Actual")
        for model_name, prediction in result["predictions"].items():
            prediction.plot(ax=axis, label=model_name.replace("_", " ").title(), color=colors[model_name])
        axis.set_title(category)
        axis.set_ylabel("Units")
        axis.legend(ncol=4, fontsize=8)
    figure.tight_layout()
    figure.savefig(output_dir / "forecast_comparison.png", dpi=150)
    plt.close(figure)

    importance = pd.concat(
        [result["feature_importance"] for result in results.values()], axis=1
    ).mean(axis=1).sort_values()
    figure, axis = plt.subplots(figsize=(8, 5))
    importance.plot.barh(ax=axis, color="#2474b5")
    axis.set_title("Mean random-forest feature importance across categories")
    axis.set_xlabel("Mean importance")
    figure.tight_layout()
    figure.savefig(output_dir / "feature_importance.png", dpi=150)
    plt.close(figure)
