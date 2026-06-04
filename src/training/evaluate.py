"""
Shared evaluation utilities.
F1 is the primary metric — accuracy is misleading on a 97/3 imbalanced dataset.
"""
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Return the full metric suite used by the Step Functions Condition step."""
    return {
        "f1": round(f1_score(y_true, y_pred, zero_division=0), 4),
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y_true, y_pred), 4),
    }


def find_optimal_threshold(y_true: np.ndarray, y_proba: np.ndarray) -> tuple[float, float]:
    """
    Grid-search the decision threshold that maximises F1.
    Default 0.5 is rarely optimal on imbalanced data.
    """
    best_threshold, best_f1 = 0.5, 0.0
    for threshold in np.arange(0.1, 0.9, 0.01):
        y_pred = (y_proba >= threshold).astype(int)
        score = f1_score(y_true, y_pred, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_threshold = threshold
    return round(float(best_threshold), 4), round(float(best_f1), 4)
