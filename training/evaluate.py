"""
Model Evaluation and 5-Task Baseline Comparison Module
Runs evaluation across:
1. Model A: Text-Only Baseline (MuRIL -> 5 Heads)
2. Model B: Image-Only Baseline (ViT -> 5 Heads)
3. Model C: Multimodal Proposed Model (ViT + MuRIL -> Fusion -> 5 Heads)
Generates the 5-task comparative research table and saves to results/baseline_comparison.csv.
"""

import json
from pathlib import Path
from typing import Dict, Any, List
import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm

from utils.config import Config
from utils.metrics import compute_all_tasks_metrics


def evaluate_model_on_test(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    config: Config,
    model_type: str = "multimodal",
) -> Dict[str, Dict[str, Any]]:
    """
    Evaluates model on test dataloader across all 5 tasks.
    """
    model.eval()
    all_preds = {
        "humour": [], "sarcasm": [], "offensive": [], "motivational": [], "overall_sentiment": []
    }
    all_targets = {
        "humour": [], "sarcasm": [], "offensive": [], "motivational": [], "overall_sentiment": []
    }

    with torch.no_grad():
        for batch in tqdm(dataloader, desc=f"Evaluating {model_type}", leave=False):
            images = batch["image"].to(device)
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            if model_type == "text_only":
                outputs = model(input_ids, attention_mask=attention_mask)
            elif model_type == "image_only":
                outputs = model(images)
            else:
                outputs = model(images, input_ids, attention_mask=attention_mask)

            all_preds["humour"].extend(torch.argmax(outputs["humour_logits"], dim=-1).cpu().tolist())
            all_preds["sarcasm"].extend(torch.argmax(outputs["sarcasm_logits"], dim=-1).cpu().tolist())
            all_preds["offensive"].extend(torch.argmax(outputs["offensive_logits"], dim=-1).cpu().tolist())
            all_preds["motivational"].extend(torch.argmax(outputs["motivational_logits"], dim=-1).cpu().tolist())
            all_preds["overall_sentiment"].extend(torch.argmax(outputs["sentiment_logits"], dim=-1).cpu().tolist())

            all_targets["humour"].extend(batch["humour_label"].tolist())
            all_targets["sarcasm"].extend(batch["sarcasm_label"].tolist())
            all_targets["offensive"].extend(batch["offensive_label"].tolist())
            all_targets["motivational"].extend(batch["motivational_label"].tolist())
            all_targets["overall_sentiment"].extend(batch["sentiment_label"].tolist())

    return compute_all_tasks_metrics(all_preds, all_targets, config)


def generate_baseline_comparison_table(
    text_results: Dict[str, Any],
    image_results: Dict[str, Any],
    multimodal_results: Dict[str, Any],
    save_path: Path,
) -> pd.DataFrame:
    """
    Generates and saves the research baseline comparison table for all 5 tasks.
    """
    tasks = [
        ("Humour", "humour"),
        ("Sarcasm", "sarcasm"),
        ("Offensive", "offensive"),
        ("Motivational", "motivational"),
        ("Overall Sentiment", "overall_sentiment"),
    ]

    rows = []
    models = [
        ("Text Only (MuRIL)", text_results),
        ("Image Only (ViT)", image_results),
        ("Multimodal (Proposed)", multimodal_results),
    ]

    for model_name, res in models:
        row = {"Model": model_name}
        for display_task, task_key in tasks:
            t_res = res.get(task_key, {})
            acc = t_res.get("accuracy", 0.0) * 100
            f1 = t_res.get("f1_macro", 0.0)
            row[f"{display_task} Acc"] = f"{acc:.2f}%"
            row[f"{display_task} F1"] = f"{f1:.4f}"
        rows.append(row)

    df = pd.DataFrame(rows)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(save_path, index=False)

    print("\n=========================================================================================")
    print("                      5-TASK RESEARCH BASELINE COMPARISON TABLE                           ")
    print("=========================================================================================")
    print(df.to_string(index=False))
    print("=========================================================================================\n")
    return df
