"""Stage 1: download the labelled comments and split them into train/test sets."""

from __future__ import annotations

import sys

import pandas as pd
from sklearn.model_selection import train_test_split

from src.utils.common import ROOT_DIR, get_logger, load_params

logger = get_logger("data_ingestion")

RAW_DIR = ROOT_DIR / "data" / "raw"


def load_data(url: str) -> pd.DataFrame:
    df = pd.read_csv(url)
    logger.info("Loaded %d rows from %s", len(df), url)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Drop missing values, duplicates and empty comments."""
    df = df.dropna().drop_duplicates()
    df = df[df["clean_comment"].str.strip() != ""]
    logger.info("%d rows left after cleaning", len(df))
    return df


def main() -> None:
    params = load_params()["data_ingestion"]

    df = clean_data(load_data(params["source_url"]))
    train, test = train_test_split(
        df,
        test_size=params["test_size"],
        random_state=params.get("random_state", 42),
        stratify=df["category"],
    )

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(RAW_DIR / "train.csv", index=False)
    test.to_csv(RAW_DIR / "test.csv", index=False)
    logger.info("Saved %d train / %d test rows to %s", len(train), len(test), RAW_DIR)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logger.exception("Data ingestion failed")
        sys.exit(1)
