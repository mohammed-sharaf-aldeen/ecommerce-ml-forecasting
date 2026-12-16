"""Run forecasting comparisons and save forecasts, metrics, and figures."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

from ecom_ml.forecasting import run_forecasting, save_forecast_plots


def main():
    sales_path = ROOT / "data" / "daily_sales.csv"
    if not sales_path.exists():
        raise FileNotFoundError("Run `python -m ecom_ml.generate_data` first.")
    results, table = run_forecasting(pd.read_csv(sales_path))
    save_forecast_plots(results, ROOT / "reports" / "figures")
    table.to_csv(ROOT / "reports" / "forecast_metrics.csv", index=False)
    metrics_path = ROOT / "reports" / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    metrics["forecasting"] = {
        "test_days": 60,
        "time_series_cv_splits": 3,
        "categories": {
            category: {"cv_mae": result["cv_mae"]}
            for category, result in results.items()
        },
        "results": table.to_dict(orient="records"),
    }
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(table.to_string(index=False, float_format=lambda value: f"{value:.3f}"))


if __name__ == "__main__":
    main()
