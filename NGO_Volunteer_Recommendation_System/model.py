"""Beginner-friendly ML helper for NGO recommendations.

This module trains a simple text classifier using scikit-learn
to map a volunteer's skill description to a recommended NGO type.
"""
from typing import Any
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


def train_model(dataset_path: str) -> Pipeline:
    """Train and return a scikit-learn pipeline.

    dataset_path: path to a CSV with columns `skill` and `label`.
    Returns a trained Pipeline that accepts raw text and predicts a label.
    """
    df = pd.read_csv(dataset_path)
    X = df['skill'].astype(str).values
    y = df['label'].astype(str).values

    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(ngram_range=(1, 2), stop_words='english')),
        ('clf', LogisticRegression(max_iter=1000, random_state=42))
    ])

    pipeline.fit(X, y)
    return pipeline


def predict_skill(model: Pipeline, skill_text: str) -> str:
    """Given a trained pipeline and a skill string, return the predicted NGO label."""
    pred = model.predict([skill_text])[0]
    return pred


if __name__ == '__main__':
    # Quick self-test when running this file directly
    m = train_model('dataset.csv')
    examples = [
        'I love teaching kids',
        'I can prepare meals for groups',
        'I have experience with first aid',
        'I do web development and databases',
        'I enjoy park cleanup and recycling'
    ]
    for ex in examples:
        print(f"{ex!r} -> {predict_skill(m, ex)}")
