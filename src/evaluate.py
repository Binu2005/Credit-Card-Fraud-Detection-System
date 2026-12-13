import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import DECISION_THRESHOLD


def evaluate_predictions(y_true, y_probability) -> dict[str, float | int]:
    y_predicted = (np.asarray(y_probability) >= DECISION_THRESHOLD).astype("int8")
    matrix = confusion_matrix(y_true, y_predicted, labels=[0, 1])
    return {
        "precision": float(
            precision_score(y_true, y_predicted, zero_division=0)
        ),
        "recall": float(recall_score(y_true, y_predicted, zero_division=0)),
        "f1": float(f1_score(y_true, y_predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_probability)),
        "pr_auc": float(average_precision_score(y_true, y_probability)),
        "threshold": DECISION_THRESHOLD,
        "true_negatives": int(matrix[0, 0]),
        "false_positives": int(matrix[0, 1]),
        "false_negatives": int(matrix[1, 0]),
        "true_positives": int(matrix[1, 1]),
    }
