"""Leakage-aware features for one-step-ahead daily sales forecasts."""

import pandas as pd


def create_features(sales):
    """Build features at each date using only sales observed before that date."""
    if not isinstance(sales.index, pd.DatetimeIndex):
        raise TypeError("sales must have a DatetimeIndex")
    sales = sales.sort_index().astype(float)
    features = pd.DataFrame(index=sales.index)
    features["lag_1"] = sales.shift(1)
    features["lag_7"] = sales.shift(7)
    features["lag_14"] = sales.shift(14)
    features["rolling_mean_7"] = sales.shift(1).rolling(7).mean()
    features["rolling_mean_28"] = sales.shift(1).rolling(28).mean()
    features["day_of_week"] = sales.index.day_of_week
    features["day_of_year"] = sales.index.day_of_year
    features["month"] = sales.index.month
    features["week_of_year"] = sales.index.isocalendar().week.astype(int).to_numpy()
    return features.dropna()
