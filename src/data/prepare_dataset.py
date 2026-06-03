"""
Merge Prometheus + HDFS datasets, engineer features, split, and upload to S3.
Uploading triggers the Step Functions pipeline via S3 event notification.
"""
import argparse
from pathlib import Path

import boto3
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.config import settings
from src.logger import get_logger

log = get_logger(__name__)


def _load_prometheus(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col="timestamp", parse_dates=True)
    # Rolling statistics capture temporal patterns that point-in-time values miss
    for col in df.columns:
        df[f"{col}_rolling_mean_5m"] = df[col].rolling(5, min_periods=1).mean()
        df[f"{col}_rolling_std_5m"] = df[col].rolling(5, min_periods=1).std().fillna(0)
    df = df.dropna()
    # Prometheus data has no labels — treat as normal (unsupervised baseline)
    df["label"] = 0
    return df.reset_index(drop=True)


def _load_hdfs(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def _validate_schema(df: pd.DataFrame) -> None:
    if df.empty:
        raise ValueError("Dataset is empty after merging sources")
    if "label" not in df.columns:
        raise ValueError("Missing required 'label' column")
    if df["label"].isna().any():
        raise ValueError("Null values found in label column")
    log.info("schema_valid", rows=len(df), features=len(df.columns) - 1)


def engineer_features(input_dir: str, output_dir: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    in_path = Path(input_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    frames = []
    prometheus_file = in_path / "prometheus_metrics.csv"
    hdfs_file = in_path / "hdfs_sessions.csv"

    if prometheus_file.exists():
        frames.append(_load_prometheus(prometheus_file))
        log.info("loaded_prometheus", rows=len(frames[-1]))

    if hdfs_file.exists():
        frames.append(_load_hdfs(hdfs_file))
        log.info("loaded_hdfs", rows=len(frames[-1]))

    if not frames:
        raise FileNotFoundError(f"No data files found in {input_dir}")

    df = pd.concat(frames, ignore_index=True, sort=False).fillna(0)
    _validate_schema(df)

    feature_cols = [c for c in df.columns if c != "label"]
    X = df[feature_cols].values
    y = df["label"].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )

    train_df = pd.DataFrame(X_train, columns=feature_cols)
    train_df["label"] = y_train

    test_df = pd.DataFrame(X_test, columns=feature_cols)
    test_df["label"] = y_test

    train_path = out_path / "train.csv"
    test_path = out_path / "test.csv"
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    log.info(
        "split_complete",
        train_rows=len(train_df),
        test_rows=len(test_df),
        anomaly_rate=f"{y.mean():.2%}",
    )
    return train_df, test_df


def upload_to_s3(local_dir: str, bucket: str, prefix: str = "data/processed") -> None:
    s3 = boto3.client("s3", region_name=settings.aws_region)
    for file in Path(local_dir).glob("*.csv"):
        key = f"{prefix}/{file.name}"
        s3.upload_file(str(file), bucket, key)
        log.info("uploaded", bucket=bucket, key=key)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/raw")
    parser.add_argument("--output", default="data/processed")
    parser.add_argument("--upload-to-s3", action="store_true")
    args = parser.parse_args()

    engineer_features(args.input, args.output)

    if args.upload_to_s3:
        upload_to_s3(args.output, settings.data_bucket)
        log.info("s3_upload_complete_pipeline_triggered")
