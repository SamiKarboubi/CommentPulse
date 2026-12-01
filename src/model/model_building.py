"""Stage 3: fit the TF-IDF vectorizer and the LightGBM classifier."""

from __future__ import annotations

import pickle
import sys

import lightgbm as lgb
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from src.utils.common import ROOT_DIR, get_logger, load_params

logger = get_logger("model_building")

TRAIN_PATH = ROOT_DIR / "data" / "interim" / "train_processed.csv"
MODEL_PATH = ROOT_DIR / "lgbm_model.pkl"
VECTORIZER_PATH = ROOT_DIR / "tfidf_vectorizer.pkl"


def build_vectorizer(max_features: int, ngram_range: tuple[int, int]) -> TfidfVectorizer:
    return TfidfVectorizer(max_features=max_features, ngram_range=ngram_range)


def build_model(learning_rate: float, max_depth: int, n_estimators: int) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        objective="multiclass",
        num_class=3,
        metric="multi_logloss",
        class_weight="balanced",
        reg_alpha=0.1,
        reg_lambda=0.1,
        learning_rate=learning_rate,
        max_depth=max_depth,
        n_estimators=n_estimators,
        verbose=-1,
    )


def save_pickle(obj, path) -> None:
    with open(path, "wb") as file:
        pickle.dump(obj, file)
    logger.info("Saved %s", path.name)


def main() -> None:
    params = load_params()["model_building"]

    train = pd.read_csv(TRAIN_PATH).fillna("")
    vectorizer = build_vectorizer(params["max_features"], tuple(params["ngram_range"]))
    X_train = vectorizer.fit_transform(train["clean_comment"].values)
    y_train = train["category"].values
    logger.info("TF-IDF matrix shape: %s", X_train.shape)

    model = build_model(params["learning_rate"], params["max_depth"], params["n_estimators"])
    model.fit(X_train, y_train)
    logger.info("LightGBM training completed")

    save_pickle(vectorizer, VECTORIZER_PATH)
    save_pickle(model, MODEL_PATH)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logger.exception("Model building failed")
        sys.exit(1)
