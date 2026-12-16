import numpy as np
import pandas as pd

from ecom_ml.features import create_features


def test_features_use_only_prior_observations_and_drop_incomplete_rows():
    dates = pd.date_range("2024-01-01", periods=40, freq="D")
    sales = pd.Series(np.arange(40, dtype=float), index=dates)
    features = create_features(sales)

    assert features.index[0] == dates[28]
    assert features.loc[dates[29], "lag_1"] == sales.loc[dates[28]]
    assert features.loc[dates[29], "rolling_mean_7"] == sales.iloc[22:29].mean()
    assert features.loc[dates[29], "rolling_mean_28"] == sales.iloc[1:29].mean()
