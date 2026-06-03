"""
Download the HDFS log dataset from LogHub.
Parses raw log lines into a structured DataFrame with an anomaly label column.
"""
import argparse
import re
from pathlib import Path

import pandas as pd
import requests

from src.logger import get_logger

log = get_logger(__name__)

LOGHUB_URL = "https://raw.githubusercontent.com/logpai/loghub/master/HDFS/HDFS_v1/HDFS.log_structured.csv"
LABELS_URL = "https://raw.githubusercontent.com/logpai/loghub/master/HDFS/HDFS_v1/anomaly_label.csv"

# Log template → numeric event ID mapping (top-20 most frequent HDFS events)
EVENT_TEMPLATE_MAP = {
    "E1": "Receiving block",
    "E2": "Served block",
    "E3": "Deleting block",
    "E5": "Exception in receiveBlock",
    "E6": "Received block",
    "E11": "PacketResponder",
    "E22": "writeBlock",
}


def _download(url: str, dest: Path) -> None:
    if dest.exists():
        log.info("cache_hit", path=str(dest))
        return
    log.info("downloading", url=url)
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        dest.write_bytes(r.content)
    log.info("download_complete", path=str(dest))


def _extract_block_id(line: str) -> str | None:
    match = re.search(r"blk_-?\d+", line)
    return match.group(0) if match else None


def build_session_features(structured_csv: Path, labels_csv: Path) -> pd.DataFrame:
    """
    Aggregate per-block-session event counts into a feature vector.
    Each row = one HDFS block session; label = 1 if anomalous.
    """
    log.info("building_session_features")
    logs = pd.read_csv(structured_csv)
    labels = pd.read_csv(labels_csv)

    # Pivot: count occurrences of each EventId per BlockId
    logs["BlockId"] = logs["Content"].apply(_extract_block_id)
    logs = logs.dropna(subset=["BlockId"])

    pivot = (
        logs.groupby(["BlockId", "EventId"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )

    label_map = labels.set_index("BlockId")["Label"].map({"Normal": 0, "Anomaly": 1})
    pivot["label"] = pivot["BlockId"].map(label_map)
    pivot = pivot.dropna(subset=["label"])
    pivot["label"] = pivot["label"].astype(int)
    pivot = pivot.drop(columns=["BlockId"])

    log.info("session_features_built", rows=len(pivot), anomaly_rate=f"{pivot['label'].mean():.2%}")
    return pivot


def download_hdfs(output_dir: str = "data/raw") -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    structured = out / "HDFS_structured.csv"
    labels = out / "HDFS_labels.csv"

    _download(LOGHUB_URL, structured)
    _download(LABELS_URL, labels)

    df = build_session_features(structured, labels)
    dest = out / "hdfs_sessions.csv"
    df.to_csv(dest, index=False)
    log.info("hdfs_dataset_ready", path=str(dest), shape=str(df.shape))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="HDFS")
    parser.add_argument("--output-dir", default="data/raw")
    args = parser.parse_args()
    download_hdfs(args.output_dir)
