"""Evaluate item-based recommendations and print example recommendations."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

from ecom_ml.recommender import ItemRecommender, evaluate_recommender


def main():
    orders_path = ROOT / "data" / "orders.csv"
    if not orders_path.exists():
        raise FileNotFoundError("Run `python -m ecom_ml.generate_data` first.")
    orders = pd.read_csv(orders_path)
    ratings = orders.rename(columns={"customer_id": "user_id", "product_id": "item_id"})
    metrics = evaluate_recommender(ratings[["user_id", "item_id", "rating"]])
    model = ItemRecommender().fit(ratings[["user_id", "item_id", "rating"]])
    example_user = model.user_item.index[0]
    example_item = model.user_item.columns[0]
    print(f"Hold-out evaluation: {metrics}")
    print(f"Example recommendations for {example_user}: {model.recommend(example_user)}")
    print(f"Similar products to {example_item}: {model.similar_products(example_item)}")
    metrics_path = ROOT / "reports" / "metrics.json"
    all_metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    all_metrics["recommender"] = metrics
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
