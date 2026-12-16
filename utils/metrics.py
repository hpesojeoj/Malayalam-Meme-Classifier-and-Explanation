"""
Evaluation Metrics Module
Calculates multi-class classification metrics across all 5 tasks:
Accuracy, Precision, Recall, Macro F1, Weighted F1, Per-class F1, and Confusion Matrices.
"""

from typing import Dict, Any, List, Optional
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


def compute_task_metrics(
    y_true: List[int],
    y_pred: List[int],
    labels: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Computes comprehensive classification metrics for a single task.
    Filters out any masked/ignored targets (-100).
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # Filter out masked samples (-100)
    valid_mask = (y_true != -100)
    if valid_mask.sum() == 0:
        return {
            "accuracy": 0.0,
            "precision_macro": 0.0,
            "recall_macro": 0.0,
            "f1_macro": 0.0,
            "f1_weighted": 0.0,
            "per_class_f1": {},
            "confusion_matrix": [],
        }

    y_true = y_true[valid_mask]
    y_pred = y_pred[valid_mask]

    acc = float(accuracy_score(y_true, y_pred))
    macro_p = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    macro_r = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    target_names = labels if labels is not None else [str(i) for i in np.unique(y_true)]
    num_classes = len(labels) if labels is not None else len(np.unique(y_true))
    all_class_indices = list(range(num_classes))

    cm = confusion_matrix(y_true, y_pred, labels=all_class_indices)
    per_class_f1 = f1_score(y_true, y_pred, average=None, labels=all_class_indices, zero_division=0)
    per_class_dict = {target_names[i]: float(per_class_f1[i]) for i in range(len(target_names))}

    return {
        "accuracy": acc,
        "precision_macro": macro_p,
        "recall_macro": macro_r,
        "f1_macro": macro_f1,
        "f1_weighted": weighted_f1,
        "per_class_f1": per_class_dict,
        "confusion_matrix": cm.tolist(),
    }


def compute_all_tasks_metrics(
    predictions: Dict[str, List[int]],
    targets: Dict[str, List[int]],
    config: Any,
) -> Dict[str, Dict[str, Any]]:
    """
    Computes metrics across all five tasks:
    humour, sarcasm, offensive, motivational, overall_sentiment.
    """
    results = {}
    task_labels_map = {
        "humour": config.humour_labels,
        "sarcasm": config.sarcasm_labels,
        "offensive": config.offensive_labels,
        "motivational": config.motivational_labels,
        "overall_sentiment": config.sentiment_labels,
    }

    for task, labels in task_labels_map.items():
        if task in predictions and task in targets:
            results[task] = compute_task_metrics(targets[task], predictions[task], labels=labels)

    return results
