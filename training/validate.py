"""
Validation Loop Module for 5 Tasks
Evaluates model on validation DataLoader across Humour, Sarcasm, Offensive,
Motivational, and Overall Sentiment dimensions.
"""

import torch
import torch.nn as nn
from typing import Dict, Any, Tuple
from tqdm import tqdm

from utils.metrics import compute_all_tasks_metrics


def validate_epoch(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    config: Any,
) -> Tuple[Dict[str, float], Dict[str, Dict[str, Any]], float]:
    """
    Validation evaluation pass returning loss, 5-task metrics, and mean joint macro F1.
    """
    model.eval()
    total_loss = 0.0
    task_losses = {
        "humour_loss": 0.0,
        "sarcasm_loss": 0.0,
        "offensive_loss": 0.0,
        "motivational_loss": 0.0,
        "sentiment_loss": 0.0,
    }
    batches = 0

    all_preds = {
        "humour": [], "sarcasm": [], "offensive": [], "motivational": [], "overall_sentiment": []
    }
    all_targets = {
        "humour": [], "sarcasm": [], "offensive": [], "motivational": [], "overall_sentiment": []
    }

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validating", leave=False):
            images = batch["image"].to(device)
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            targets = {
                "humour": batch["humour_label"].to(device),
                "sarcasm": batch["sarcasm_label"].to(device),
                "offensive": batch["offensive_label"].to(device),
                "motivational": batch["motivational_label"].to(device),
                "sentiment": batch["sentiment_label"].to(device),
            }

            outputs = model(images, input_ids, attention_mask=attention_mask)
            loss, loss_dict = criterion(outputs, targets)

            total_loss += loss_dict["total_loss"]
            for k in task_losses:
                task_losses[k] += loss_dict.get(k, 0.0)
            batches += 1

            # Argmax predictions
            pred_h = torch.argmax(outputs["humour_logits"], dim=-1).cpu().tolist()
            pred_s = torch.argmax(outputs["sarcasm_logits"], dim=-1).cpu().tolist()
            pred_o = torch.argmax(outputs["offensive_logits"], dim=-1).cpu().tolist()
            pred_m = torch.argmax(outputs["motivational_logits"], dim=-1).cpu().tolist()
            pred_sent = torch.argmax(outputs["sentiment_logits"], dim=-1).cpu().tolist()

            all_preds["humour"].extend(pred_h)
            all_preds["sarcasm"].extend(pred_s)
            all_preds["offensive"].extend(pred_o)
            all_preds["motivational"].extend(pred_m)
            all_preds["overall_sentiment"].extend(pred_sent)

            all_targets["humour"].extend(targets["humour"].cpu().tolist())
            all_targets["sarcasm"].extend(targets["sarcasm"].cpu().tolist())
            all_targets["offensive"].extend(targets["offensive"].cpu().tolist())
            all_targets["motivational"].extend(targets["motivational"].cpu().tolist())
            all_targets["overall_sentiment"].extend(targets["sentiment"].cpu().tolist())

    avg_losses = {"val_loss": total_loss / max(1, batches)}
    for k, v in task_losses.items():
        avg_losses[f"val_{k}"] = v / max(1, batches)

    all_metrics = compute_all_tasks_metrics(all_preds, all_targets, config)

    # Compute joint validation score: average macro F1 across all 5 tasks
    f1_scores = [all_metrics[t]["f1_macro"] for t in all_metrics if "f1_macro" in all_metrics[t]]
    mean_f1 = float(sum(f1_scores) / max(1, len(f1_scores)))

    return avg_losses, all_metrics, mean_f1
