"""Helpers shared by every pipeline stage: paths, logging and parameters."""

from __future__ import annotations

import logging
from pathlib import Path

import yaml

ROOT_DIR = Path(__file__).resolve().parents[2]
LOG_DIR = ROOT_DIR / "logs"
PARAMS_PATH = ROOT_DIR / "params.yaml"

_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"


def get_logger(name: str) -> logging.Logger:
    """Return a logger that prints to the console and writes errors to logs/<name>.log."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(logging.DEBUG)
    formatter = logging.Formatter(_FORMAT)

    console = logging.StreamHandler()
    console.setLevel(logging.DEBUG)
    console.setFormatter(formatter)
    logger.addHandler(console)

    LOG_DIR.mkdir(exist_ok=True)
    file_handler = logging.FileHandler(LOG_DIR / f"{name}.log", delay=True)
    file_handler.setLevel(logging.ERROR)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    logger.propagate = False
    return logger


def load_params(path: Path = PARAMS_PATH) -> dict:
    """Load the DVC parameters file."""
    with open(path, encoding="utf-8") as file:
        return yaml.safe_load(file)
