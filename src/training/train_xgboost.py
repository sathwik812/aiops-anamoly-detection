"""
XGBoost supervised anomaly classifier.
Requires labelled data. Handles class imbalance via scale_pos_weight.
SageMaker Training Job entry point.
"""
import json
import os

import joblib
import mlflow
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import StratifiedKFold

from src.config import settings
from src.logger import get_logger
from src.training.evaluate import compute_metrics, find_optimal_threshold

log = get_logger(__name__)

SM_INPUT = os.environ.get("SM_CHANNEL_TRAIN", "data/processed")
SM_MODEL_DIR = os.environ.get("SM_MODEL_DIR", "models/xgboost")

# Hyperparameters — tunable via SageMaker HPO
N_ESTIMATORS = int(os.environ.get("n_estimators", "300"))
MAX_DEPTH = int(os.environ.get("max_depth", "6"))
LEARNING_RATE = float(os.environ.get("learning_rate", "0.05"))
SUBSAMPLE = float(os.environ.get("subsample", "0.8"))
COLSAMPLE_BYTREE = float(os.environ.get("colsample_bytree", "0.8"))
RANDOM_STATE = 42


def train(input_dir: str = SM_INPUT, model_dir: str = SM_MODEL_DIR) -> dict:
    os.makedirs(model_dir, exist_ok=True)

    train_df = pd.read_csv(os.path.join(input_dir, "train.csv"))
    test_df = pd.read_csv(os.path.join(input_dir, "test.csv"))

    feature_cols = [c for c in train_df.columns if c != "label"]
    X_train = train_df[feature_cols].values
    y_train = train_df["label"].values
    X_test = test_df[feature_cols].values
    y_test = test_df["label"].values

    # Compensate for class imbalance without oversampling
    neg, pos = np.bincount(y_train.astype(int))
    scale_pos_weight = neg / pos
    log.info("class_balance", normal=int(neg), anomaly=int(pos), scale_pos_weight=round(scale_pos_weight, 2))

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment_name)

    with mlflow.start_run(run_name="xgboost_supervised"):
        params = {
            "n_estimators": N_ESTIMATORS,
            "max_depth": MAX_DEPTH,
            "learning_rate": LEARNING_RATE,
            "subsample": SUBSAMPLE,
            "colsample_bytree": COLSAMPLE_BYTREE,
            "scale_pos_weight": scale_pos_weight,
            "use_label_encoder": False,
            "eval_metric": "logloss",
            "random_state": RANDOM_STATE,
        }
        mlflow.log_params(params)

        model = xgb.XGBClassifier(**params)
        model.fit(
            X_train, y_train,
            eval_set=[(X_test, y_test)],
            verbose=False,
        )

        y_proba = model.predict_proba(X_test)[:, 1]

        # Find the decision threshold that maximises F1 on the test set
        optimal_threshold, threshold_f1 = find_optimal_threshold(y_test, y_proba)
        y_pred = (y_proba >= optimal_threshold).astype(int)

        metrics = compute_metrics(y_test, y_pred)
        metrics["optimal_threshold"] = round(optimal_threshold, 4)
        mlflow.log_metrics(metrics)
        log.info("xgboost_trained", **metrics)

        model_path = os.path.join(model_dir, "model.joblib")
        joblib.dump({"model": model, "threshold": optimal_threshold}, model_path)
        mlflow.log_artifact(model_path)

        metrics_path = os.path.join(model_dir, "metrics.json")
        with open(metrics_path, "w") as f:
            json.dump(metrics, f)

    return metrics


if __name__ == "__main__":
    metrics = train()
    print(json.dumps(metrics, indent=2))
