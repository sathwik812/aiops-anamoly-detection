"""
Export Prometheus metrics to CSV for model training.
Queries the range API and flattens multi-dimensional time-series into a feature matrix.
"""
import argparse
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests

from src.config import settings
from src.logger import get_logger

log = get_logger(__name__)

# Metrics that characterise normal infrastructure behaviour
QUERIES = {
    "cpu_usage": 'avg(rate(node_cpu_seconds_total{mode!="idle"}[5m])) * 100',
    "memory_usage": "(1 - node_memory_MemAvailable_bytes / node_memory_MemTotal_bytes) * 100",
    "disk_io_read": "rate(node_disk_read_bytes_total[5m])",
    "disk_io_write": "rate(node_disk_written_bytes_total[5m])",
    "network_rx": "rate(node_network_receive_bytes_total[5m])",
    "network_tx": "rate(node_network_transmit_bytes_total[5m])",
    "http_request_rate": 'rate(http_requests_total[5m])',
    "http_error_rate": 'rate(http_requests_total{status=~"5.."}[5m])',
    "http_latency_p99": 'histogram_quantile(0.99, rate(http_request_duration_seconds_bucket[5m]))',
}


def _query_range(base_url: str, query: str, start: datetime, end: datetime, step: str = "60s") -> pd.Series:
    """Execute a Prometheus range query and return a time-indexed Series."""
    resp = requests.get(
        f"{base_url}/api/v1/query_range",
        params={"query": query, "start": start.isoformat(), "end": end.isoformat(), "step": step},
        timeout=30,
    )
    resp.raise_for_status()
    result = resp.json()

    if result["status"] != "success" or not result["data"]["result"]:
        return pd.Series(dtype=float)

    # Aggregate across all label combinations by taking the mean
    frames = []
    for series in result["data"]["result"]:
        values = pd.DataFrame(series["values"], columns=["timestamp", "value"])
        values["timestamp"] = pd.to_datetime(values["timestamp"], unit="s", utc=True)
        values["value"] = pd.to_numeric(values["value"], errors="coerce")
        frames.append(values.set_index("timestamp")["value"])

    return pd.concat(frames, axis=1).mean(axis=1)


def export_metrics(prometheus_url: str, output_path: str, lookback_hours: int = 24) -> None:
    end = datetime.now(tz=timezone.utc)
    start = end - timedelta(hours=lookback_hours)

    log.info("exporting_prometheus_metrics", start=start.isoformat(), end=end.isoformat(), queries=list(QUERIES.keys()))

    series = {}
    for name, query in QUERIES.items():
        try:
            series[name] = _query_range(prometheus_url, query, start, end)
            log.info("query_ok", metric=name, points=len(series[name]))
        except Exception as exc:
            log.warning("query_failed", metric=name, error=str(exc))
            series[name] = pd.Series(dtype=float)

    df = pd.DataFrame(series).dropna(how="all")
    df.index.name = "timestamp"
    df.to_csv(output_path)
    log.info("export_complete", rows=len(df), path=output_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export Prometheus metrics to CSV")
    parser.add_argument("--prometheus-url", default=settings.prometheus_url)
    parser.add_argument("--output", default="data/raw/prometheus_metrics.csv")
    parser.add_argument("--lookback-hours", type=int, default=24)
    args = parser.parse_args()

    export_metrics(args.prometheus_url, args.output, args.lookback_hours)
