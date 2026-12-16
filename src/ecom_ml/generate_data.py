"""Generate deterministic synthetic e-commerce sales, orders, and reviews."""

from pathlib import Path

import numpy as np
import pandas as pd


SEED = 42
CATEGORIES = ["Electronics", "Home", "Beauty", "Sports", "Books"]
PRODUCTS_PER_CATEGORY = 10
CUSTOMER_COUNT = 2_000
ORDER_COUNT = 20_000
REVIEW_COUNT = 1_500
START_DATE = "2024-01-01"
END_DATE = "2025-12-31"

POSITIVE_TEMPLATES = [
    "I really like this {product}; it works well and feels {quality}.",
    "The {product} is {quality}, and I am happy with this purchase.",
    "Good value for money. This {product} is easy to use.",
    "A lovely {product} that arrived quickly and works as expected.",
    "This is a great {product}; the quality is better than I expected.",
]
NEUTRAL_TEMPLATES = [
    "The {product} is okay and works as described.",
    "This {product} is average; it does the basic job.",
    "I have mixed feelings about this {product}, but it is usable.",
    "The {product} arrived on time. Nothing special so far.",
    "An ordinary {product}; the quality seems acceptable.",
]
NEGATIVE_TEMPLATES = [
    "I am disappointed with this {product}; it feels {quality}.",
    "The {product} stopped working and was difficult to use.",
    "Poor value for money. I would not recommend this {product}.",
    "This {product} arrived damaged and the quality is disappointing.",
    "I do not like this {product}; it did not work as expected.",
]


def _make_daily_sales(rng):
    dates = pd.date_range(START_DATE, END_DATE, freq="D")
    day_number = np.arange(len(dates))
    yearly = np.sin(2 * np.pi * day_number / 365.25)
    weekly = np.sin(2 * np.pi * dates.day_of_week.to_numpy() / 7 - 0.8)
    promo_dates = set(rng.choice(len(dates), size=12, replace=False).tolist())
    rows = []
    category_bases = [34, 28, 25, 22, 30]
    for category, base in zip(CATEGORIES, category_bases):
        category_offset = CATEGORIES.index(category) * 0.6
        trend = np.linspace(0, 0.18, len(dates))
        category_seasonality = 0.12 + 0.06 * np.cos(
            2 * np.pi * (day_number + category_offset * 20) / 365.25
        )
        seasonal_multiplier = (
            1 + 0.16 * yearly + 0.12 * weekly + category_seasonality
        )
        noise = rng.normal(0, 3.5, len(dates))
        promo = np.ones(len(dates))
        for day in promo_dates:
            promo[day] = rng.uniform(1.45, 1.9)
        units = np.maximum(
            1, np.rint(base * (1 + trend) * seasonal_multiplier * promo + noise)
        ).astype(int)
        rows.extend(
            {
                "date": date.strftime("%Y-%m-%d"),
                "category": category,
                "units_sold": int(quantity),
                "revenue": round(float(quantity) * (18 + 4 * CATEGORIES.index(category)), 2),
            }
            for date, quantity in zip(dates, units)
        )
    return pd.DataFrame(rows)


def _make_products():
    rows = []
    for category in CATEGORIES:
        for number in range(1, PRODUCTS_PER_CATEGORY + 1):
            rows.append(
                {
                    "product_id": f"{category[:3].upper()}-{number:02d}",
                    "category": category,
                    "product_name": f"{category} item {number:02d}",
                }
            )
    return pd.DataFrame(rows)


def _make_orders_and_reviews(rng, products):
    order_dates = pd.to_datetime(
        rng.integers(
            pd.Timestamp(START_DATE).value // 10**9,
            (pd.Timestamp(END_DATE) + pd.Timedelta(days=1)).value // 10**9,
            size=ORDER_COUNT,
        ),
        unit="s",
    ).normalize()
    product_indices = rng.integers(0, len(products), size=ORDER_COUNT)
    ratings = rng.choice([1, 2, 3, 4, 5], size=ORDER_COUNT, p=[0.08, 0.12, 0.2, 0.32, 0.28])
    orders = pd.DataFrame(
        {
            "order_id": [f"O{number:06d}" for number in range(1, ORDER_COUNT + 1)],
            "date": order_dates.strftime("%Y-%m-%d"),
            "customer_id": [f"C{value:04d}" for value in rng.integers(1, CUSTOMER_COUNT + 1, ORDER_COUNT)],
            "product_id": products.iloc[product_indices]["product_id"].to_numpy(),
            "category": products.iloc[product_indices]["category"].to_numpy(),
            "quantity": rng.integers(1, 4, size=ORDER_COUNT),
            "rating": ratings,
        }
    )
    review_order_indices = rng.choice(ORDER_COUNT, size=REVIEW_COUNT, replace=False)
    reviews = orders.iloc[review_order_indices][
        ["customer_id", "product_id", "category", "date", "rating"]
    ].copy()
    reviews.insert(0, "review_id", [f"R{number:05d}" for number in range(1, REVIEW_COUNT + 1)])
    product_names = products.set_index("product_id")["product_name"]
    positive_quality = ["comfortable", "reliable", "well made", "useful", "excellent"]
    negative_quality = ["cheap", "unreliable", "poorly made", "flimsy", "low quality"]
    texts = []
    for row in reviews.itertuples(index=False):
        product = product_names.loc[row.product_id]
        if row.rating >= 4:
            template = rng.choice(POSITIVE_TEMPLATES)
            quality = rng.choice(positive_quality)
        elif row.rating <= 2:
            template = rng.choice(NEGATIVE_TEMPLATES)
            quality = rng.choice(negative_quality)
        else:
            template = rng.choice(NEUTRAL_TEMPLATES)
            quality = "average"
        texts.append(template.format(product=product, quality=quality))
    reviews["review_text"] = texts
    return orders, reviews


def generate_data(output_dir="data", seed=SEED):
    """Write all generated CSV files and return their paths."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    products = _make_products()
    daily_sales = _make_daily_sales(rng)
    orders, reviews = _make_orders_and_reviews(rng, products)
    outputs = {
        "daily_sales.csv": daily_sales,
        "products.csv": products,
        "orders.csv": orders,
        "reviews.csv": reviews,
    }
    paths = []
    for filename, frame in outputs.items():
        path = output_dir / filename
        frame.to_csv(path, index=False)
        paths.append(path)
    return paths


if __name__ == "__main__":
    for generated_path in generate_data():
        print(f"Wrote {generated_path}")
