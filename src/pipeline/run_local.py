"""
Local pipeline runner — executes all stages without AWS.
Use this for development and CI. Use AWS only for final validation + screenshots.
"""
import argparse
import json
from pathlib import Path

from src.data.prepare_dataset import engineer_features
from src.logger import get_logger
from src.training.train_isolation_forest import train as train_if
from src.training.train_xgboost import train as train_xgb

log = get_logger(__name__)

STAGES = ["data", "train_if", "train_xgb", "compare"]


def run_pipeline(mode: str = "full", no_aws: bool = True) -> None:
    log.info("local_pipeline_start", mode=mode, no_aws=no_aws)

    # Stage 1 — Feature engineering
    log.info("stage_start", stage="data")
    train_df, test_df = engineer_features("data/raw", "data/processed")
    log.info("stage_complete", stage="data", train_rows=len(train_df), test_rows=len(test_df))

    if mode == "data":
        return

    # Stage 2 — Isolation Forest baseline
    log.info("stage_start", stage="isolation_forest")
    if_metrics = train_if("data/processed", "models/isolation_forest")
    log.info("stage_complete", stage="isolation_forest", **if_metrics)

    if mode == "baseline":
        return

    # Stage 3 — XGBoost upgraded model
    log.info("stage_start", stage="xgboost")
    xgb_metrics = train_xgb("data/processed", "models/xgboost")
    log.info("stage_complete", stage="xgboost", **xgb_metrics)

    # Stage 4 — Compare and select winner
    winner = "xgboost" if xgb_metrics["f1"] > if_metrics["f1"] else "isolation_forest"
    comparison = {
        "isolation_forest": if_metrics,
        "xgboost": xgb_metrics,
        "winner": winner,
        "f1_improvement": round(xgb_metrics["f1"] - if_metrics["f1"], 4),
    }

    Path("reports").mkdir(exist_ok=True)
    with open("reports/model_comparison.json", "w") as f:
        json.dump(comparison, f, indent=2)

    log.info("pipeline_complete", winner=winner, comparison=comparison)
    print(f"\n{'='*50}")
    print(f"  Winner: {winner.upper()}")
    print(f"  Isolation Forest F1: {if_metrics['f1']}")
    print(f"  XGBoost F1:          {xgb_metrics['f1']}")
    print(f"  Improvement:         +{comparison['f1_improvement']}")
    print(f"{'='*50}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run AIOps pipeline locally")
    parser.add_argument("--mode", choices=["full", "data", "baseline"], default="full")
    parser.add_argument("--no-aws", action="store_true", default=True)
    args = parser.parse_args()
    run_pipeline(args.mode, args.no_aws)
