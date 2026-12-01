"""Stage 5: register the evaluated model in the MLflow Model Registry.

The new version receives the alias configured in params.yaml (``staging`` by
default). The API serves ``models:/<name>@<alias>``, so promoting a model is a
matter of moving the alias, with no image rebuild.
"""

from __future__ import annotations

import json
import os
import sys

import mlflow
from mlflow import MlflowClient

from src.utils.common import ROOT_DIR, get_logger, load_params

logger = get_logger("model_registration")

EXPERIMENT_INFO_PATH = ROOT_DIR / "experiment_info.json"


def register(model_uri: str, name: str, alias: str) -> str:
    version = mlflow.register_model(model_uri, name)
    MlflowClient().set_registered_model_alias(name, alias, version.version)
    return version.version


def main() -> None:
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)

    mlflow_params = load_params()["mlflow"]
    info = json.loads(EXPERIMENT_INFO_PATH.read_text(encoding="utf-8"))

    name = mlflow_params["registered_model_name"]
    alias = mlflow_params["alias"]
    version = register(info["model_uri"], name, alias)
    logger.info("Registered %s version %s with alias '%s'", name, version, alias)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logger.exception("Model registration failed")
        sys.exit(1)
