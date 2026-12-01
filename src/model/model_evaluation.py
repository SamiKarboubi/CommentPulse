"""Stage 4: evaluate the model on the test set and log the run to MLflow.

The tracking server is read from the MLFLOW_TRACKING_URI environment variable.
Without it, MLflow logs to a local store, so the pipeline also runs offline.
"""

from __future__ import annotations

import json
import os
import pickle
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import mlflow.sklearn  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from mlflow.models import infer_signature  # noqa: E402
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix  # noqa: E402

from src.utils.common import ROOT_DIR, get_logger, load_params  # noqa: E402

logger = get_logger("model_evaluation")

TEST_PATH = ROOT_DIR / "data" / "interim" / "test_processed.csv"
MODEL_PATH = ROOT_DIR / "lgbm_model.pkl"
VECTORIZER_PATH = ROOT_DIR / "tfidf_vectorizer.pkl"
REPORTS_DIR = ROOT_DIR / "reports"
METRICS_PATH = REPORTS_DIR / "metrics.json"
CONFUSION_MATRIX_PATH = REPORTS_DIR / "confusion_matrix.png"
EXPERIMENT_INFO_PATH = ROOT_DIR / "experiment_info.json"

LABELS = [-1, 0, 1]
LABEL_NAMES = ["negative", "neutral", "positive"]


def load_pickle(path):
    with open(path, "rb") as file:
        return pickle.load(file)


def compute_metrics(y_true, y_pred) -> dict:
    report = classification_report(
        y_true, y_pred, labels=LABELS, target_names=LABEL_NAMES, output_dict=True, zero_division=0
    )
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": report["macro avg"]["f1-score"],
        "weighted_f1": report["weighted avg"]["f1-score"],
    }
    for name in LABEL_NAMES:
        for metric in ("precision", "recall", "f1-score"):
            metrics[f"{name}_{metric.replace('-score', '')}"] = report[name][metric]
    return metrics


def plot_confusion_matrix(y_true, y_pred, path) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    plt.figure(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=LABEL_NAMES, yticklabels=LABEL_NAMES)
    plt.title("Confusion matrix (test set)")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def main() -> None:
    params = load_params()
    mlflow_params = params["mlflow"]

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    logger.info("MLflow tracking URI: %s", mlflow.get_tracking_uri())
    mlflow.set_experiment(mlflow_params["experiment_name"])

    model = load_pickle(MODEL_PATH)
    vectorizer = load_pickle(VECTORIZER_PATH)
    test = pd.read_csv(TEST_PATH).fillna("")

    X_test = vectorizer.transform(test["clean_comment"].values)
    y_test = test["category"].values
    y_pred = model.predict(X_test)

    metrics = compute_metrics(y_test, y_pred)
    logger.info("Accuracy: %.4f | macro F1: %.4f", metrics["accuracy"], metrics["macro_f1"])

    REPORTS_DIR.mkdir(exist_ok=True)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    plot_confusion_matrix(y_test, y_pred, CONFUSION_MATRIX_PATH)

    with mlflow.start_run() as run:
        mlflow.log_params(params["model_building"])
        mlflow.log_params({f"data_{k}": v for k, v in params["data_ingestion"].items()})
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(CONFUSION_MATRIX_PATH))
        mlflow.log_artifact(str(VECTORIZER_PATH))

        input_example = pd.DataFrame(X_test[:5].toarray(), columns=vectorizer.get_feature_names_out())
        signature = infer_signature(input_example, model.predict(X_test[:5]))
        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            name="lgbm_model",
            signature=signature,
            input_example=input_example,
        )

        mlflow.set_tags({"model_type": "LightGBM", "task": "sentiment-analysis", "features": "tfidf-1-3gram"})

    EXPERIMENT_INFO_PATH.write_text(
        json.dumps({"run_id": run.info.run_id, "model_uri": model_info.model_uri}, indent=2),
        encoding="utf-8",
    )
    logger.info("Logged run %s (model %s)", run.info.run_id, model_info.model_uri)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logger.exception("Model evaluation failed")
        sys.exit(1)
