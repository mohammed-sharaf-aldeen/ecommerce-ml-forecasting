import pandas as pd

from ecom_ml.recommender import ItemRecommender


def test_recommendations_exclude_items_already_rated():
    ratings = pd.DataFrame(
        [
            ("u1", "a", 5),
            ("u1", "b", 4),
            ("u2", "a", 5),
            ("u2", "b", 4),
            ("u2", "c", 5),
            ("u3", "a", 5),
            ("u3", "c", 4),
        ],
        columns=["user_id", "item_id", "rating"],
    )

    recommendations = ItemRecommender().fit(ratings).recommend("u1", n=5)

    assert recommendations
    assert all(item_id not in {"a", "b"} for item_id, _ in recommendations)
