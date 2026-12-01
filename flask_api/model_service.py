"""Loads the sentiment model and turns raw comments into labels."""

from __future__ import annotations

import logging
import pickle
from dataclasses import dataclass
from typing import Any, Protocol

import pandas as pd

from flask_api.config import Settings
from src.utils.text import preprocess_comment

logger = logging.getLogger(__name__)

LABELS = {1: "positive", 0: "neutral", -1: "negative"}


class SentimentPredictor(Protocol):
    source: str

    def predict(self, comments: list[str]) -> list[int]: ...


@dataclass
class SentimentModel:
    model: Any
    vectorizer: Any
    source: str
    # MLflow pyfunc models were logged with a named-column signature and expect a
    # DataFrame; the raw LightGBM model works directly on the sparse matrix.
    needs_dataframe: bool = False

    def predict(self, comments: list[str]) -> list[int]:
        cleaned = [preprocess_comment(comment) for comment in comments]
        features = self.vectorizer.transform(cleaned)
        if self.needs_dataframe:
            features = pd.DataFrame(features.toarray(), columns=self.vectorizer.get_feature_names_out())
        return [int(label) for label in self.model.predict(features)]


def _load_pickle(path):
    with open(path, "rb") as file:
        return pickle.load(file)


def _load_from_mlflow(settings: Settings) -> SentimentModel:
    import mlflow

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    model = mlflow.pyfunc.load_model(settings.mlflow_model_uri)

    # Use the vectorizer logged with the same run, so model and features always match.
    vectorizer_path = settings.vectorizer_path
    run_id = model.metadata.run_id
    if run_id:
        try:
            vectorizer_path = mlflow.artifacts.download_artifacts(
                run_id=run_id, artifact_path="tfidf_vectorizer.pkl"
            )
        except Exception:  # noqa: BLE001 - fall back to the local vectorizer
            logger.warning("Vectorizer not found in run %s, using local file", run_id)

    return SentimentModel(
        model=model,
        vectorizer=_load_pickle(vectorizer_path),
        source=settings.mlflow_model_uri,
        needs_dataframe=True,
    )


def _load_local(settings: Settings) -> SentimentModel:
    return SentimentModel(
        model=_load_pickle(settings.model_path),
        vectorizer=_load_pickle(settings.vectorizer_path),
        source=f"local:{settings.model_path.name}",
    )


def load_model(settings: Settings) -> SentimentModel:
    if settings.mlflow_tracking_uri:
        logger.info("Loading model %s from MLflow", settings.mlflow_model_uri)
        return _load_from_mlflow(settings)
    logger.info("Loading local model %s", settings.model_path)
    return _load_local(settings)


def summarize(labels: list[int]) -> dict:
    """Count labels and compute a sentiment score between -1 and 1."""
    total = len(labels)
    counts = {str(value): labels.count(value) for value in LABELS}
    score = round(sum(labels) / total, 3) if total else 0.0
    return {"total": total, "counts": counts, "score": score}
