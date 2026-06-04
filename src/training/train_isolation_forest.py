"""
Isolation Forest baseline model.
Unsupervised — trained on normal data only, no labels required.
SageMaker Training Job entry point: reads from /opt/ml/input, writes to /opt/ml/model.
"""
import json
import os

import joblib
import mlflow
import pandas as pd
from sklearn.ensemble import IsolationForest

from src.config import settings
from src.logger import get_logger
from src.training.evaluate import compute_metrics

log = get_logger(__name__)

# SageMaker mounts data here at runtime
SM_INPUT = os.environ.get("SM_CHANNEL_TRAIN", "data/processed")
SM_MODEL_DIR = os.environ.get("SM_MODEL_DIR", "models/isolation_forest")

# Hyperparameters injected by SageMaker or overridden locally
CONTAMINATION = float(os.environ.get("contamination", "0.05"))
N_ESTIMATORS = int(os.environ.get("n_estimators", "200"))
MAX_SAMPLES = os.environ.get("max_samples", "auto")
RANDOM_STATE = 42


def train(input_dir: str = SM_INPUT, model_dir: str = SM_MODEL_DIR) -> dict:
    os.makedirs(model_dir, exist_ok=True)

    train_df = pd.read_csv(os.path.join(input_dir, "train.csv"))
    test_df = pd.read_csv(os.path.join(input_dir, "test.csv"))

    feature_cols = [c for c in train_df.columns if c != "label"]
    # Train only on normal samples — Isolation Forest learns the normal manifold
    X_train = train_df[train_df["label"] == 0][feature_cols].values
    X_test = test_df[feature_cols].values
    y_test = test_df["label"].values

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment_name)

    with mlflow.start_run(run_name="isolation_forest_baseline"):
        params = {
            "contamination": CONTAMINATION,
            "n_estimators": N_ESTIMATORS,
            "max_samples": MAX_SAMPLES,
            "random_state": RANDOM_STATE,
        }
        mlflow.log_params(params)

        model = IsolationForest(**params)
        model.fit(X_train)

        # IsolationForest returns -1 (anomaly) / 1 (normal) — remap to 0/1
        raw_preds = model.predict(X_test)
        y_pred = (raw_preds == -1).astype(int)

        metrics = compute_metrics(y_test, y_pred)
        mlflow.log_metrics(metrics)
        log.info("isolation_forest_trained", **metrics)

        model_path = os.path.join(model_dir, "model.joblib")
        joblib.dump(model, model_path)
        mlflow.log_artifact(model_path)

        # Write metrics for Step Functions Condition step to read
        metrics_path = os.path.join(model_dir, "metrics.json")
        with open(metrics_path, "w") as f:
            json.dump(metrics, f)

    return metrics


if __name__ == "__main__":
    metrics = train()
    print(json.dumps(metrics, indent=2))
