"""Item-based collaborative filtering and a popularity evaluation baseline."""

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


class ItemRecommender:
    """Recommend unseen products from item-item cosine similarity."""

    def __init__(self):
        self.user_item = None
        self.item_similarity = None
        self.popularity = None

    def fit(self, ratings):
        required = {"user_id", "item_id", "rating"}
        missing = required.difference(ratings.columns)
        if missing:
            raise ValueError(f"ratings is missing columns: {sorted(missing)}")
        self.user_item = ratings.pivot_table(
            index="user_id", columns="item_id", values="rating", aggfunc="mean", fill_value=0
        )
        similarities = cosine_similarity(self.user_item.T).copy()
        np.fill_diagonal(similarities, 0)
        self.item_similarity = pd.DataFrame(
            similarities,
            index=self.user_item.columns,
            columns=self.user_item.columns,
        )
        self.popularity = ratings.groupby("item_id").size().sort_values(ascending=False)
        return self

    def _require_fit(self):
        if self.user_item is None:
            raise RuntimeError("Call fit(ratings) before requesting recommendations")

    def recommend(self, user_id, n=5):
        """Return (item_id, score) pairs for products not rated by the user."""
        self._require_fit()
        if user_id not in self.user_item.index:
            raise KeyError(f"unknown user_id: {user_id}")
        if n < 0:
            raise ValueError("n must be non-negative")
        user_ratings = self.user_item.loc[user_id]
        purchased = user_ratings[user_ratings > 0]
        scores = self.item_similarity.loc[:, purchased.index].dot(purchased)
        scores = scores.drop(index=purchased.index, errors="ignore")
        scores = scores[scores > 0].sort_values(ascending=False, kind="stable")
        return [(item_id, float(score)) for item_id, score in scores.head(n).items()]

    def similar_products(self, item_id, n=5):
        """Return the most similar other products as (item_id, similarity) pairs."""
        self._require_fit()
        if item_id not in self.item_similarity.index:
            raise KeyError(f"unknown item_id: {item_id}")
        if n < 0:
            raise ValueError("n must be non-negative")
        return [
            (other_id, float(score))
            for other_id, score in self.item_similarity.loc[item_id]
            .drop(index=item_id)
            .sort_values(ascending=False, kind="stable")
            .head(n)
            .items()
            if score > 0
        ]


def evaluate_recommender(ratings, k=5, seed=42):
    """Compare item-based recommendations and popularity using one held-out item/user."""
    interactions = ratings.groupby(["user_id", "item_id"], as_index=False)["rating"].mean()
    rng = np.random.default_rng(seed)
    train_parts = []
    held_out = []
    for _, user_rows in interactions.groupby("user_id", sort=True):
        if len(user_rows) < 2:
            train_parts.append(user_rows)
            continue
        held_index = int(rng.integers(0, len(user_rows)))
        held_out.append(user_rows.iloc[held_index])
        train_parts.append(user_rows.drop(user_rows.index[held_index]))
    if not held_out:
        raise ValueError("at least one user must have two or more distinct items")
    train = pd.concat(train_parts, ignore_index=True)
    model = ItemRecommender().fit(train)
    popularity = train.groupby("item_id").size().sort_values(ascending=False)
    item_hits = 0
    popularity_hits = 0
    evaluated = 0
    for row in held_out:
        user_id, target = row["user_id"], row["item_id"]
        recommendations = [item for item, _ in model.recommend(user_id, n=k)]
        popular_items = [
            item
            for item in popularity.index
            if item not in set(train.loc[train["user_id"] == user_id, "item_id"])
        ][:k]
        item_hits += target in recommendations
        popularity_hits += target in popular_items
        evaluated += 1
    return {
        "evaluated_users": int(evaluated),
        "k": int(k),
        "item_based_hit_rate": float(item_hits / evaluated),
        "popularity_hit_rate": float(popularity_hits / evaluated),
    }
