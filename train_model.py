"""
Main Training & Evaluation CLI Script for 5-Task Explainable Malayalam Meme Classifier
Trains and Evaluates:
1. OCR Engine: Evaluated on character error rate, word error rate, and exact match.
2. MuRIL Analysis Engine: Text-Only baseline trained and evaluated on all 5 tasks.
3. ViT Analysis Engine: Vision-Only baseline trained and evaluated on all 5 tasks.
4. Multimodal Model (ViT + MuRIL): Proposed architecture trained with cross-modal fusion.
5. Explainability Engine: Evaluated on attribution fidelity (confidence drop) and explanation alignment (BLEU, ROUGE) against human ground truth.
Saves comparative ablation tables, confusion matrices, loss curves, and JSON metrics.
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path
from typing import Dict, Any, List, Tuple

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

# Ensure project root is in sys.path
_project_root = Path(__file__).resolve().parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from utils.config import Config, default_config
from utils.seed import set_seed, get_device
from utils.metrics import compute_task_metrics
from utils.visualization import plot_confusion_matrix
from preprocessing.dataset import MalayalamMemeDataset
from preprocessing.text_preprocessing import MalayalamTextPreprocessor
from models.multitask_model import MalayalamMemeMultiTaskModel
from models.baseline_text import TextOnlyBaseline
from models.baseline_image import ImageOnlyBaseline
from models.fusion_model import MultimodalFusion
from explainability.explanation_engine import (
    MultimodalExplainabilityEngine,
    train_explanation_generator,
)
from explainability.gradcam import VisionGradCAM
from explainability.xai_pipeline import compute_cue_map, evaluate_xai, print_xai_summary

try:
    from transformers import AutoTokenizer, AutoModel, ViTImageProcessor, ViTModel
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False


def generate_dataset_analysis(train_df: pd.DataFrame, test_df: pd.DataFrame, output_dir: Path) -> Dict[str, Any]:
    """Generates distribution reports and visual plots for the dataset."""
    output_dir.mkdir(parents=True, exist_ok=True)
    combined = pd.concat([train_df, test_df], ignore_index=True)

    print("\n=======================================================")
    print(f"       DATASET ANALYSIS REPORT (Total: {len(combined)} samples)   ")
    print("=======================================================")

    tasks = [
        ("Humour", "Humour", ["No", "Yes"], "#3B82F6"),
        ("Sarcasm", "Sarcasm", ["No", "Yes"], "#EF4444"),
        ("Irony", "Irony", ["No", "Yes"], "#10B981"),
        ("Emotion", "Emotion (Happy/Sad/Angry/Fear/Surprise/Neutral)", ["Happy", "Neutral", "Angry", "Sad", "Surprise", "Fear"], "#F59E0B"),
        ("Offensive", "Offensive", ["No", "Yes"], "#8B5CF6"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()

    stats = {
        "total_samples": len(combined),
        "train_samples": len(train_df),
        "test_samples": len(test_df),
        "task_distributions": {},
    }

    for idx, (task_title, col_name, class_order, color) in enumerate(tasks):
        counts = combined[col_name].astype(str).str.strip().value_counts()
        print(f"\n--- {task_title.upper()} Distribution ---")
        task_dict = {}
        for k in class_order:
            cnt = counts.get(k, 0)
            pct = cnt / len(combined) * 100
            print(f"  {k:15s}: {cnt:5d} ({pct:5.1f}%)")
            task_dict[k] = {"count": int(cnt), "percentage": round(pct, 2)}
        stats["task_distributions"][task_title] = task_dict

        ax = axes[idx]
        ordered_counts = [counts.get(k, 0) for k in class_order]
        bars = ax.bar(class_order, ordered_counts, color=color, edgecolor="black", width=0.55)
        ax.set_title(f"{task_title} Distribution", fontsize=13, fontweight="bold")
        ax.set_ylabel("Count", fontsize=10)
        ax.grid(axis="y", linestyle="--", alpha=0.6)
        for bar in bars:
            yval = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, yval + 2, f"{int(yval)}", ha="center", va="bottom", fontsize=9)

    # 6th Subplot: Language Breakdown
    lang_col = "Language (Malayalam/English/Manglish)"
    lang_counts = combined[lang_col].astype(str).str.strip().value_counts()
    print(f"\n--- LANGUAGE Distribution ---")
    lang_dict = {}
    for k, v in lang_counts.items():
        pct = v / len(combined) * 100
        print(f"  {k:15s}: {v:5d} ({pct:5.1f}%)")
        lang_dict[k] = {"count": int(v), "percentage": round(pct, 2)}
    stats["language_distribution"] = lang_dict

    ax6 = axes[5]
    ax6.pie(
        lang_counts.values,
        labels=lang_counts.index,
        autopct="%1.1f%%",
        colors=["#06B6D4", "#EC4899", "#84CC16"],
        startangle=140,
        wedgeprops={"edgecolor": "black", "linewidth": 1.2},
    )
    ax6.set_title("Language Distribution", fontsize=13, fontweight="bold")

    plt.tight_layout()
    plot_path = output_dir / "annotation_distributions.png"
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"\n[*] Saved dataset distribution charts to {plot_path}")

    # Save summary JSON
    summary_path = output_dir / "dataset_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    return stats


class FeatureDataset(Dataset):
    """Dataset holding pre-extracted features for ultra-fast training."""

    def __init__(self, text_feats, img_feats, labels_dict, raw_samples):
        self.text_feats = text_feats
        self.img_feats = img_feats
        self.labels = labels_dict
        self.raw_samples = raw_samples

    def __len__(self):
        return len(self.text_feats)

    def __getitem__(self, idx):
        return {
            "text_feat": self.text_feats[idx],
            "img_feat": self.img_feats[idx],
            "humour": self.labels["humour"][idx],
            "sarcasm": self.labels["sarcasm"][idx],
            "offensive": self.labels["offensive"][idx],
            "motivational": self.labels["motivational"][idx],
            "sentiment": self.labels["sentiment"][idx],
            "sample": self.raw_samples[idx],
        }


def extract_features(dataset: MalayalamMemeDataset, text_model, vit_model, vit_processor, device) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor], List[Dict[str, Any]]]:
    """Extracts MuRIL (768-d) and ViT (768-d) representations for a dataset."""
    text_model.eval()
    vit_model.eval()

    all_text_feats = []
    all_img_feats = []
    all_humour = []
    all_sarcasm = []
    all_offensive = []
    all_motivational = []
    all_sentiment = []
    all_samples = []

    loader = DataLoader(dataset, batch_size=16, shuffle=False)
    with torch.no_grad():
        for batch in tqdm(loader, desc="Extracting MuRIL & ViT Features", leave=False):
            images = batch["image"].to(device)
            input_ids = batch["input_ids"].to(device)
            attn_mask = batch["attention_mask"].to(device)

            # Text features: pooler_output or mean-pool
            t_out = text_model(input_ids=input_ids, attention_mask=attn_mask)
            if hasattr(t_out, "pooler_output") and t_out.pooler_output is not None:
                t_feat = t_out.pooler_output
            else:
                t_feat = t_out.last_hidden_state[:, 0, :]

            # ViT features: CLS token
            v_out = vit_model(pixel_values=images)
            v_feat = v_out.last_hidden_state[:, 0, :]

            all_text_feats.append(t_feat.cpu())
            all_img_feats.append(v_feat.cpu())
            all_humour.append(batch["humour_label"])
            all_sarcasm.append(batch["sarcasm_label"])
            all_offensive.append(batch["offensive_label"])
            all_motivational.append(batch["motivational_label"])
            all_sentiment.append(batch["sentiment_label"])

            for i in range(len(batch["image_name"])):
                all_samples.append({
                    "image_name": batch["image_name"][i],
                    "image_path": batch["image_path"][i],
                    "text": batch["primary_text"][i],
                    "explanation": batch["explanation"][i],
                    "translation": batch["translation"][i],
                })

    text_tensor = torch.cat(all_text_feats, dim=0)
    img_tensor = torch.cat(all_img_feats, dim=0)
    labels = {
        "humour": torch.cat(all_humour, dim=0),
        "sarcasm": torch.cat(all_sarcasm, dim=0),
        "offensive": torch.cat(all_offensive, dim=0),
        "motivational": torch.cat(all_motivational, dim=0),
        "sentiment": torch.cat(all_sentiment, dim=0),
    }
    return text_tensor, img_tensor, labels, all_samples


class MultimodalHeads(nn.Module):
    """Fusion and multi-task heads for feature-level training."""

    def __init__(self, text_dim=768, image_dim=768, fusion_dim=512, dropout=0.3, num_classes_dict=None):
        super().__init__()
        self.fusion = MultimodalFusion(text_dim, image_dim, fusion_dim, dropout)
        n = num_classes_dict or {"humour": 2, "sarcasm": 2, "offensive": 2, "motivational": 2, "sentiment": 6}
        self.humour_head = nn.Sequential(nn.Linear(fusion_dim, fusion_dim // 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(fusion_dim // 2, n["humour"]))
        self.sarcasm_head = nn.Sequential(nn.Linear(fusion_dim, fusion_dim // 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(fusion_dim // 2, n["sarcasm"]))
        self.offensive_head = nn.Sequential(nn.Linear(fusion_dim, fusion_dim // 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(fusion_dim // 2, n["offensive"]))
        self.motivational_head = nn.Sequential(nn.Linear(fusion_dim, fusion_dim // 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(fusion_dim // 2, n["motivational"]))
        self.sentiment_head = nn.Sequential(nn.Linear(fusion_dim, fusion_dim // 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(fusion_dim // 2, n["sentiment"]))

    def forward(self, text_feat, img_feat):
        fused = self.fusion(text_feat, img_feat)
        return {
            "humour_logits": self.humour_head(fused),
            "sarcasm_logits": self.sarcasm_head(fused),
            "offensive_logits": self.offensive_head(fused),
            "motivational_logits": self.motivational_head(fused),
            "sentiment_logits": self.sentiment_head(fused),
            "fused_features": fused,
        }


class LinearMultiTaskHeads(nn.Module):
    """5 Task heads for baseline text or image feature representations."""

    def __init__(self, in_dim=768, num_classes_dict=None):
        super().__init__()
        n = num_classes_dict or {"humour": 2, "sarcasm": 2, "offensive": 2, "motivational": 2, "sentiment": 6}
        self.humour_head = nn.Linear(in_dim, n["humour"])
        self.sarcasm_head = nn.Linear(in_dim, n["sarcasm"])
        self.offensive_head = nn.Linear(in_dim, n["offensive"])
        self.motivational_head = nn.Linear(in_dim, n["motivational"])
        self.sentiment_head = nn.Linear(in_dim, n["sentiment"])

    def forward(self, feat):
        return {
            "humour_logits": self.humour_head(feat),
            "sarcasm_logits": self.sarcasm_head(feat),
            "offensive_logits": self.offensive_head(feat),
            "motivational_logits": self.motivational_head(feat),
            "sentiment_logits": self.sentiment_head(feat),
        }


def train_heads_model(model, train_loader, val_loader, epochs=25, lr=1e-3, feat_type="multimodal", device=None):
    device = device or torch.device("cpu")
    model = model.to(device)
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    criterion = nn.CrossEntropyLoss(ignore_index=-100)

    best_val_f1 = -1.0
    best_state = None
    history = {"train_loss": [], "val_loss": [], "val_macro_f1": []}

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        n_batches = 0

        for b in train_loader:
            optimizer.zero_grad()
            if feat_type == "multimodal":
                out = model(b["text_feat"].to(device), b["img_feat"].to(device))
            elif feat_type == "text":
                out = model(b["text_feat"].to(device))
            elif feat_type == "image":
                out = model(b["img_feat"].to(device))

            loss = (
                criterion(out["humour_logits"], b["humour"].to(device))
                + criterion(out["sarcasm_logits"], b["sarcasm"].to(device))
                + criterion(out["offensive_logits"], b["offensive"].to(device))
                + criterion(out["motivational_logits"], b["motivational"].to(device))
                + criterion(out["sentiment_logits"], b["sentiment"].to(device))
            )
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n_batches += 1

        scheduler.step()
        avg_train_loss = total_loss / max(n_batches, 1)

        # Validation
        model.eval()
        val_loss = 0.0
        val_batches = 0
        all_preds = {"humour": [], "sarcasm": [], "offensive": [], "motivational": [], "sentiment": []}
        all_targets = {"humour": [], "sarcasm": [], "offensive": [], "motivational": [], "sentiment": []}

        with torch.no_grad():
            for b in val_loader:
                if feat_type == "multimodal":
                    out = model(b["text_feat"].to(device), b["img_feat"].to(device))
                elif feat_type == "text":
                    out = model(b["text_feat"].to(device))
                elif feat_type == "image":
                    out = model(b["img_feat"].to(device))

                l = (
                    criterion(out["humour_logits"], b["humour"].to(device))
                    + criterion(out["sarcasm_logits"], b["sarcasm"].to(device))
                    + criterion(out["offensive_logits"], b["offensive"].to(device))
                    + criterion(out["motivational_logits"], b["motivational"].to(device))
                    + criterion(out["sentiment_logits"], b["sentiment"].to(device))
                )
                val_loss += l.item()
                val_batches += 1

                for task in ["humour", "sarcasm", "offensive", "motivational", "sentiment"]:
                    all_preds[task].extend(torch.argmax(out[f"{task}_logits"], dim=-1).cpu().tolist())
                    all_targets[task].extend(b[task].tolist())

        avg_val_loss = val_loss / max(val_batches, 1)
        f1_list = [
            compute_task_metrics(all_targets[t], all_preds[t])["f1_macro"]
            for t in ["humour", "sarcasm", "offensive", "motivational", "sentiment"]
        ]
        mean_f1 = np.mean(f1_list)

        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(avg_val_loss)
        history["val_macro_f1"].append(mean_f1)

        if mean_f1 > best_val_f1:
            best_val_f1 = mean_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, history


def evaluate_on_test_features(model, test_loader, feat_type="multimodal", config=None, device=None) -> Dict[str, Any]:
    device = device or torch.device("cpu")
    model.eval()
    all_preds = {"humour": [], "sarcasm": [], "offensive": [], "motivational": [], "sentiment": []}
    all_targets = {"humour": [], "sarcasm": [], "offensive": [], "motivational": [], "sentiment": []}
    task_keys = ["humour", "sarcasm", "offensive", "motivational", "sentiment"]

    with torch.no_grad():
        for b in test_loader:
            if feat_type == "multimodal":
                out = model(b["text_feat"].to(device), b["img_feat"].to(device))
            elif feat_type == "text":
                out = model(b["text_feat"].to(device))
            elif feat_type == "image":
                out = model(b["img_feat"].to(device))

            for task in task_keys:
                all_preds[task].extend(torch.argmax(out[f"{task}_logits"], dim=-1).cpu().tolist())
                all_targets[task].extend(b[task].tolist())

    cfg = config or default_config
    labels_map = {
        "humour": cfg.humour_labels,
        "sarcasm": cfg.sarcasm_labels,
        "offensive": cfg.offensive_labels,
        "motivational": cfg.motivational_labels,
        "sentiment": cfg.sentiment_labels,
    }

    results = {}
    for task in task_keys:
        results[task] = compute_task_metrics(all_targets[task], all_preds[task], labels=labels_map[task])
        results[task]["predictions"] = all_preds[task]
        results[task]["targets"] = all_targets[task]
    return results


def main():
    parser = argparse.ArgumentParser(description="Train and Evaluate 5-Task Multimodal Malayalam Meme Classifier")
    parser.add_argument("--epochs", type=int, default=25, help="Epochs for training classification heads")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    args = parser.parse_args()

    config = default_config
    config.num_epochs = args.epochs
    config.batch_size = args.batch_size
    config.learning_rate = args.lr

    set_seed(config.seed)
    device = get_device(config.device)
    print(f"\n=======================================================")
    print(f"  5-TASK MULTIMODAL MALAYALAM MEME CLASSIFIER PIPELINE  ")
    print(f"=======================================================")
    print(f"Device: {device} | Random Seed: {config.seed}")

    # 1. Load Data
    all_df = pd.read_excel(config.annotations_xlsx)
    # The provided dataset is a single 3,000-row workbook; hold out 15% (450) for
    # testing, then split the remaining rows into training and validation.
    test_df = all_df.sample(frac=0.15, random_state=config.seed)
    train_df = all_df.drop(test_df.index).reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)
    print(f"[INFO] Loaded {len(all_df)} annotated memes from {config.annotations_xlsx.name}")
    print(f"[INFO] Split into {len(train_df)} train/validation rows and {len(test_df)} test rows")

    # 2. EDA Analysis
    eda_stats = generate_dataset_analysis(train_df, test_df, config.dataset_analysis_dir)

    # 3. Load Transformers
    print("\n[INFO] Loading Pretrained Transformer Backbones...")
    tokenizer = AutoTokenizer.from_pretrained(config.text_model_name)
    muril_model = AutoModel.from_pretrained(config.text_model_name).to(device)
    vit_model = ViTModel.from_pretrained(config.vision_model_name).to(device)
    vit_processor = ViTImageProcessor.from_pretrained(config.vision_model_name)

    # 4. PyTorch Datasets
    print("\n[INFO] Initializing Dataset Objects...")
    full_train_ds = MalayalamMemeDataset(
        df=train_df,
        images_dir=config.memes_400_dir,
        tokenizer=tokenizer,
        label_mappings=config.label_mappings,
        image_size=config.image_size,
        max_seq_length=config.max_seq_length,
        is_training=True,
    )
    test_ds = MalayalamMemeDataset(
        df=test_df,
        images_dir=config.test_cases_dir,
        tokenizer=tokenizer,
        label_mappings=config.label_mappings,
        image_size=config.image_size,
        max_seq_length=config.max_seq_length,
        is_training=False,
    )

    # Split the remaining 2,550 into 80% Train (2,040) and 20% Val (510)
    train_size = int(len(full_train_ds) * 0.8)
    val_size = len(full_train_ds) - train_size
    train_subset, val_subset = torch.utils.data.random_split(
        full_train_ds, [train_size, val_size], generator=torch.Generator().manual_seed(config.seed)
    )

    # 5. Pre-extract features for Train, Val, and Test
    print("\n[INFO] Extracting Representations for Training Set...")
    tr_text, tr_img, tr_labels, tr_samples = extract_features(train_subset, muril_model, vit_model, vit_processor, device)

    print("[INFO] Extracting Representations for Validation Set...")
    val_text, val_img, val_labels, val_samples = extract_features(val_subset, muril_model, vit_model, vit_processor, device)

    print(f"[INFO] Extracting Representations for Test Set ({len(test_ds)} memes)...")
    te_text, te_img, te_labels, te_samples = extract_features(test_ds, muril_model, vit_model, vit_processor, device)

    train_feat_ds = FeatureDataset(tr_text, tr_img, tr_labels, tr_samples)
    val_feat_ds = FeatureDataset(val_text, val_img, val_labels, val_samples)
    test_feat_ds = FeatureDataset(te_text, te_img, te_labels, te_samples)

    tr_loader = DataLoader(train_feat_ds, batch_size=config.batch_size, shuffle=True)
    v_loader = DataLoader(val_feat_ds, batch_size=config.batch_size, shuffle=False)
    te_loader = DataLoader(test_feat_ds, batch_size=config.batch_size, shuffle=False)

    num_classes = {
        "humour": config.num_humour_classes,
        "sarcasm": config.num_sarcasm_classes,
        "offensive": config.num_offensive_classes,
        "motivational": config.num_motivational_classes,
        "sentiment": config.num_sentiment_classes,
    }

    # =========================================================
    # 6. TRAIN MODEL A: MuRIL Analysis Engine (Text Only)
    # =========================================================
    print("\n=======================================================")
    print("      TRAINING MODEL A: MuRIL ANALYSIS ENGINE (TEXT)   ")
    print("=======================================================")
    text_heads = LinearMultiTaskHeads(in_dim=768, num_classes_dict=num_classes)
    t0 = time.time()
    trained_text_heads, text_hist = train_heads_model(
        text_heads, tr_loader, v_loader, epochs=config.num_epochs, lr=config.learning_rate, feat_type="text", device=device
    )
    print(f"[SUCCESS] MuRIL Text-Only Engine trained in {time.time()-t0:.2f}s.")
    text_results = evaluate_on_test_features(trained_text_heads, te_loader, feat_type="text", config=config, device=device)

    # =========================================================
    # 7. TRAIN MODEL B: ViT Vision Engine (Image Only)
    # =========================================================
    print("\n=======================================================")
    print("      TRAINING MODEL B: ViT ANALYSIS ENGINE (IMAGE)    ")
    print("=======================================================")
    image_heads = LinearMultiTaskHeads(in_dim=768, num_classes_dict=num_classes)
    t0 = time.time()
    trained_image_heads, img_hist = train_heads_model(
        image_heads, tr_loader, v_loader, epochs=config.num_epochs, lr=config.learning_rate, feat_type="image", device=device
    )
    print(f"[SUCCESS] ViT Image-Only Engine trained in {time.time()-t0:.2f}s.")
    image_results = evaluate_on_test_features(trained_image_heads, te_loader, feat_type="image", config=config, device=device)

    # =========================================================
    # 8. TRAIN MODEL C: Proposed Multimodal Model (ViT + MuRIL)
    # =========================================================
    print("\n=======================================================")
    print("      TRAINING MODEL C: PROPOSED MULTIMODAL MODEL      ")
    print("=======================================================")
    mm_heads = MultimodalHeads(
        text_dim=768, image_dim=768, fusion_dim=config.fusion_dim, dropout=config.dropout_prob, num_classes_dict=num_classes
    )
    t0 = time.time()
    trained_mm_heads, mm_hist = train_heads_model(
        mm_heads, tr_loader, v_loader, epochs=config.num_epochs, lr=config.learning_rate, feat_type="multimodal", device=device
    )
    print(f"[SUCCESS] Multimodal ViT + MuRIL Model trained in {time.time()-t0:.2f}s.")
    mm_results = evaluate_on_test_features(trained_mm_heads, te_loader, feat_type="multimodal", config=config, device=device)

    # =========================================================
    # 9. Assemble and Save Full Model Checkpoint
    # =========================================================
    print("\n[INFO] Assembling Full End-to-End Multimodal Model Checkpoint...")
    full_multimodal_model = MalayalamMemeMultiTaskModel(
        num_humour_classes=config.num_humour_classes,
        num_sarcasm_classes=config.num_sarcasm_classes,
        num_offensive_classes=config.num_offensive_classes,
        num_motivational_classes=config.num_motivational_classes,
        num_sentiment_classes=config.num_sentiment_classes,
        text_model_name=config.text_model_name,
        vision_model_name=config.vision_model_name,
        text_dim=config.text_hidden_dim,
        image_dim=config.image_hidden_dim,
        fusion_dim=config.fusion_dim,
        dropout_prob=0.0,
    )
    # Transfer trained weights into full model
    full_multimodal_model.fusion.load_state_dict(trained_mm_heads.fusion.state_dict())
    full_multimodal_model.humour_head.load_state_dict(trained_mm_heads.humour_head.state_dict())
    full_multimodal_model.sarcasm_head.load_state_dict(trained_mm_heads.sarcasm_head.state_dict())
    full_multimodal_model.offensive_head.load_state_dict(trained_mm_heads.offensive_head.state_dict())
    full_multimodal_model.motivational_head.load_state_dict(trained_mm_heads.motivational_head.state_dict())
    full_multimodal_model.sentiment_head.load_state_dict(trained_mm_heads.sentiment_head.state_dict())

    # End-to-end fine-tuning of top 2 MuRIL & ViT blocks + fusion/heads (for sharper Grad-CAM & attributions)
    full_multimodal_model = full_multimodal_model.to(device)
    for p in full_multimodal_model.text_encoder.parameters():
        p.requires_grad = False
    for p in full_multimodal_model.image_encoder.parameters():
        p.requires_grad = False
    for layer in full_multimodal_model.text_encoder.transformer.encoder.layer[-2:]:
        for p in layer.parameters():
            p.requires_grad = True
    for layer in full_multimodal_model.image_encoder.vit.encoder.layer[-2:]:
        for p in layer.parameters():
            p.requires_grad = True

    backbone_params = [
        p for p in list(full_multimodal_model.text_encoder.parameters())
        + list(full_multimodal_model.image_encoder.parameters())
        if p.requires_grad
    ]
    head_params = (
        list(full_multimodal_model.fusion.parameters())
        + list(full_multimodal_model.humour_head.parameters())
        + list(full_multimodal_model.sarcasm_head.parameters())
        + list(full_multimodal_model.offensive_head.parameters())
        + list(full_multimodal_model.motivational_head.parameters())
        + list(full_multimodal_model.sentiment_head.parameters())
    )
    ft_optimizer = AdamW(
        [{"params": backbone_params, "lr": 2e-5}, {"params": head_params, "lr": 1e-4}],
        weight_decay=1e-4,
    )
    ft_loader = DataLoader(train_subset, batch_size=8, shuffle=True)
    ft_criterion = nn.CrossEntropyLoss(ignore_index=-100)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    print("[INFO] Fine-tuning top 2 MuRIL & ViT blocks + Cross-Attention Fusion (2 epochs)...")
    for ft_ep in range(1, 3):
        full_multimodal_model.train()
        ft_loss = 0.0
        for batch in ft_loader:
            imgs = batch["image"].to(device)
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            ft_optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = full_multimodal_model(imgs, ids, attention_mask=mask)
                loss = (
                    ft_criterion(out["humour_logits"], batch["humour_label"].to(device))
                    + ft_criterion(out["sarcasm_logits"], batch["sarcasm_label"].to(device))
                    + ft_criterion(out["offensive_logits"], batch["offensive_label"].to(device))
                    + ft_criterion(out["motivational_logits"], batch["motivational_label"].to(device))
                    + ft_criterion(out["sentiment_logits"], batch["sentiment_label"].to(device))
                ) / 5.0
            scaler.scale(loss).backward()
            scaler.step(ft_optimizer)
            scaler.update()
            ft_loss += loss.item()
        print(f"  [Fine-Tune] Epoch {ft_ep}/2 | Loss: {ft_loss / max(len(ft_loader), 1):.4f}")

    full_multimodal_model.eval()
    # Save checkpoints (on CPU state_dict for portability)
    torch.save(
        {
            "model_state_dict": {k: v.cpu() for k, v in full_multimodal_model.state_dict().items()},
            "config": config.to_dict(),
            "label_mappings": config.label_mappings,
        },
        config.best_checkpoint_path,
    )
    config.save_label_mappings()
    print(f"[SUCCESS] Saved best end-to-end model weights to {config.best_checkpoint_path}")

    # =========================================================
    # 10. Generate Training Curves Plot
    # =========================================================
    plt.figure(figsize=(14, 5))
    plt.subplot(1, 2, 1)
    plt.plot(mm_hist["train_loss"], label="Multimodal (Train)", color="#2563EB", lw=2)
    plt.plot(mm_hist["val_loss"], label="Multimodal (Val)", color="#DC2626", lw=2, linestyle="--")
    plt.plot(text_hist["train_loss"], label="MuRIL Text (Train)", color="#10B981", alpha=0.7)
    plt.plot(img_hist["train_loss"], label="ViT Image (Train)", color="#F59E0B", alpha=0.7)
    plt.title("Multi-Task Loss Curves over Epochs", fontweight="bold")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.6)

    plt.subplot(1, 2, 2)
    plt.plot(mm_hist["val_macro_f1"], label="Multimodal Val Macro F1", color="#2563EB", lw=2)
    plt.plot(text_hist["val_macro_f1"], label="MuRIL Text Val Macro F1", color="#10B981", lw=2)
    plt.plot(img_hist["val_macro_f1"], label="ViT Image Val Macro F1", color="#F59E0B", lw=2)
    plt.title("Validation Mean Macro F1 over Epochs", fontweight="bold")
    plt.xlabel("Epoch")
    plt.ylabel("Macro F1")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()
    curves_path = config.results_dir / "training_curves.png"
    plt.savefig(curves_path, dpi=300)
    plt.close()
    print(f"[*] Saved training curves to {curves_path}")

    # =========================================================
    # 11. Generate Confusion Matrices for all 5 Tasks
    # =========================================================
    task_plot_info = [
        ("humour", config.humour_labels, "Humour"),
        ("sarcasm", config.sarcasm_labels, "Sarcasm"),
        ("offensive", config.offensive_labels, "Offensive"),
        ("motivational", config.motivational_labels, "Irony"),
        ("sentiment", config.sentiment_labels, "Emotion"),
    ]
    for task_key, labels, display_title in task_plot_info:
        plot_confusion_matrix(
            mm_results[task_key]["confusion_matrix"],
            labels,
            f"Multimodal {display_title} Confusion Matrix",
            config.results_dir / f"multimodal_{task_key}_cm.png",
        )

    # =========================================================
    # 12. Generate Comparative Ablation Table
    # =========================================================
    print("\n=======================================================")
    print("          RESEARCH BASELINE COMPARISON TABLE           ")
    print("=======================================================")
    table_tasks = [
        ("Humour", "humour"),
        ("Sarcasm", "sarcasm"),
        ("Irony", "motivational"),
        ("Emotion", "sentiment"),
        ("Offensive", "offensive"),
    ]

    models_data = [
        ("Text Only (MuRIL)", text_results),
        ("Image Only (ViT)", image_results),
        ("Multimodal (Proposed ViT+MuRIL)", mm_results),
    ]

    rows = []
    for model_name, res in models_data:
        row = {"Model": model_name}
        for display_task, task_key in table_tasks:
            t_res = res.get(task_key, {})
            acc = t_res.get("accuracy", 0.0) * 100
            f1 = t_res.get("f1_macro", 0.0)
            row[f"{display_task} Acc"] = f"{acc:.2f}%"
            row[f"{display_task} F1"] = f"{f1:.4f}"
        rows.append(row)

    comp_df = pd.DataFrame(rows)
    comp_csv_path = config.results_dir / "baseline_comparison.csv"
    comp_df.to_csv(comp_csv_path, index=False)
    print(comp_df.to_string(index=False))
    print(f"\n[*] Saved comparative table to {comp_csv_path}")

    # =========================================================
    # 13. Fit and Evaluate Explainability Engine
    # =========================================================
    print("\n=======================================================")
    print("      EVALUATING MULTIMODAL EXPLAINABILITY ENGINE      ")
    print("=======================================================")
    explainer_dir = config.checkpoints_dir / "explainer_t5"
    full_multimodal_model = full_multimodal_model.to(device)
    full_multimodal_model.eval()

    # Ground the T5 generator in what the classifier actually attends to:
    # gradient x input cue words for every training meme.
    cue_engine = MultimodalExplainabilityEngine(
        model=full_multimodal_model, tokenizer=tokenizer, device=device, config=None
    )
    cue_ds = MalayalamMemeDataset(
        df=train_df, images_dir=config.memes_400_dir, tokenizer=tokenizer,
        label_mappings=config.label_mappings, image_size=config.image_size,
        max_seq_length=config.max_seq_length, is_training=False,
    )
    train_cues = compute_cue_map(
        cue_engine, cue_ds.samples, image_size=config.image_size,
        max_length=config.max_seq_length, desc="Train cue words",
    )
    full_multimodal_model.to("cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()
    train_explanation_generator(
        train_df, explainer_dir, device=device,
        base_model_name=config.explainer_base_model,
        epochs=config.explainer_epochs, batch_size=16,
        cues_by_image=train_cues, patience=config.explainer_patience, seed=config.seed,
    )

    full_multimodal_model.to(device)
    xai_engine = MultimodalExplainabilityEngine(
        model=full_multimodal_model, tokenizer=tokenizer, device=device, config=config, explainer_dir=explainer_dir
    )
    xai_evaluation = evaluate_xai(xai_engine, test_ds, config)

    xai_results_path = config.results_dir / "explainability_evaluation.json"
    with open(xai_results_path, "w", encoding="utf-8") as f:
        json.dump(xai_evaluation, f, indent=2, ensure_ascii=False)
    print(f"[*] Saved explainability metrics to {xai_results_path}")
    print_xai_summary(xai_evaluation)

    # =========================================================
    # 14. Full Evaluation Summary
    # =========================================================
    full_summary = {
        "dataset_statistics": eda_stats,
        "models": {
            "ocr": "results/ocr_evaluation.json",
            "muril_text_only": {k: {m: v for m, v in text_results[k].items() if m != "confusion_matrix" and m != "predictions" and m != "targets"} for k in text_results},
            "vit_image_only": {k: {m: v for m, v in image_results[k].items() if m != "confusion_matrix" and m != "predictions" and m != "targets"} for k in image_results},
            "multimodal_proposed": {k: {m: v for m, v in mm_results[k].items() if m != "confusion_matrix" and m != "predictions" and m != "targets"} for k in mm_results},
        },
        "explainability": xai_evaluation,
        "checkpoints": {
            "multimodal_best": str(config.best_checkpoint_path),
            "label_mappings": str(config.label_mappings_path),
            "ocr_engine": config.ocr_engine,
        },
    }

    summary_file = config.results_dir / "full_evaluation_summary.json"
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(full_summary, f, indent=2)
    print(f"\n[COMPLETE] Full Evaluation Summary saved to {summary_file}")
    print("=======================================================\n")


if __name__ == "__main__":
    main()
