"""Stage 2: clean the raw comments with the same function the API uses."""

from __future__ import annotations

import sys

import pandas as pd

from src.utils.common import ROOT_DIR, get_logger
from src.utils.text import ensure_nltk_data, preprocess_comment

logger = get_logger("data_preprocessing")

RAW_DIR = ROOT_DIR / "data" / "raw"
INTERIM_DIR = ROOT_DIR / "data" / "interim"


def normalize_text(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["clean_comment"] = df["clean_comment"].astype(str).map(preprocess_comment)
    return df


def main() -> None:
    ensure_nltk_data()
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)

    for split in ("train", "test"):
        df = pd.read_csv(RAW_DIR / f"{split}.csv")
        normalize_text(df).to_csv(INTERIM_DIR / f"{split}_processed.csv", index=False)
        logger.info("Processed %d %s rows", len(df), split)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logger.exception("Data preprocessing failed")
        sys.exit(1)
