"""Run pretrained sentiment inference and save metrics and plots."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

from ecom_ml.sentiment import analyze_reviews, save_sentiment_plots


def main():
    reviews_path = ROOT / "data" / "reviews.csv"
    if not reviews_path.exists():
        raise FileNotFoundError("Run `python -m ecom_ml.generate_data` first.")
    reviews, metrics = analyze_reviews(pd.read_csv(reviews_path))
    save_sentiment_plots(reviews, metrics["confusion_matrix"], ROOT / "reports" / "figures")
    metrics_path = ROOT / "reports" / "metrics.json"
    all_metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    all_metrics["sentiment"] = metrics
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
