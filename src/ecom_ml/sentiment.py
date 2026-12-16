"""Hugging Face sentiment inference and rating-label evaluation."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix
from transformers import pipeline


MODEL_NAME = "distilbert-base-uncased-finetuned-sst-2-english"


def rating_label(rating):
    if rating >= 4:
        return "positive"
    if rating <= 2:
        return "negative"
    return None


def analyze_reviews(reviews, batch_size=32):
    """Predict sentiment on review text and compare non-neutral ratings."""
    sentiment_pipeline = pipeline(
        "sentiment-analysis",
        model=MODEL_NAME,
        device=-1,
    )
    predictions = sentiment_pipeline(
        reviews["review_text"].astype(str).tolist(),
        batch_size=batch_size,
        truncation=True,
    )
    result = reviews.copy()
    result["sentiment"] = [
        "positive" if prediction["label"].upper() in {"POSITIVE", "LABEL_1"} else "negative"
        for prediction in predictions
    ]
    result["sentiment_score"] = [
        prediction["score"] if sentiment == "positive" else -prediction["score"]
        for prediction, sentiment in zip(predictions, result["sentiment"])
    ]
    result["rating_label"] = result["rating"].map(rating_label)
    scored = result.dropna(subset=["rating_label"])
    labels = ["negative", "positive"]
    matrix = confusion_matrix(scored["rating_label"], scored["sentiment"], labels=labels)
    metrics = {
        "evaluated_reviews": int(len(scored)),
        "accuracy": float(accuracy_score(scored["rating_label"], scored["sentiment"])),
        "labels": labels,
        "confusion_matrix": matrix.tolist(),
    }
    result["date"] = pd.to_datetime(result["date"])
    return result, metrics


def save_sentiment_plots(scored_reviews, confusion, output_dir="reports/figures"):
    """Save rating-label confusion matrix and sentiment summaries by category/month."""
    from pathlib import Path

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(5, 4))
    image = axis.imshow(confusion, cmap="Blues")
    axis.set_xticks([0, 1], labels=["Negative", "Positive"])
    axis.set_yticks([0, 1], labels=["Negative", "Positive"])
    axis.set_xlabel("Predicted")
    axis.set_ylabel("Rating-derived label")
    axis.set_title("Sentiment confusion matrix")
    for row in range(2):
        for column in range(2):
            axis.text(column, row, str(confusion[row][column]), ha="center", va="center")
    figure.colorbar(image, ax=axis, label="Reviews")
    figure.tight_layout()
    figure.savefig(output_dir / "sentiment_confusion.png", dpi=150)
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    category_mean = scored_reviews.groupby("category")["sentiment_score"].mean().sort_values()
    category_mean.plot.barh(ax=axes[0], color="#2474b5")
    axes[0].set_title("Average sentiment by category")
    axes[0].set_xlabel("Signed model confidence")
    monthly = (
        scored_reviews.assign(month=scored_reviews["date"].dt.to_period("M").dt.to_timestamp())
        .groupby("month")["sentiment_score"]
        .mean()
    )
    monthly.plot(ax=axes[1], marker="o", color="#e28e2c")
    axes[1].set_title("Average sentiment by month")
    axes[1].set_ylabel("Signed model confidence")
    axes[1].set_xlabel("")
    figure.tight_layout()
    figure.savefig(output_dir / "sentiment_trends.png", dpi=150)
    plt.close(figure)
