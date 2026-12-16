"""
Training Pipeline Module for 5-Task Meme Classification
Executes multi-task training with AdamW, CosineAnnealingLR, early stopping,
mixed precision, best checkpoint saving, and label mappings export.
"""

import os
import json
from pathlib import Path
from typing import Dict, Any, Optional
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from utils.seed import set_seed, get_device
from utils.config import Config
from utils.visualization import plot_training_history
from training.losses import MaskedMultiTaskLoss
from training.validate import validate_epoch


def train_multimodal_model(
    model: nn.Module,
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    config: Config,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """
    Main multi-task training loop across 5 tasks.
    """
    set_seed(config.seed)
    device = device or get_device(config.device)
    model = model.to(device)

    # Save label mappings
    config.save_label_mappings()

    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    scheduler = CosineAnnealingLR(optimizer, T_max=config.num_epochs, eta_min=1e-6)

    criterion = MaskedMultiTaskLoss(
        humour_weight=config.humour_weight,
        sarcasm_weight=config.sarcasm_weight,
        offensive_weight=config.offensive_weight,
        motivational_weight=config.motivational_weight,
        sentiment_weight=config.sentiment_weight,
    ).to(device)

    use_amp = config.mixed_precision and torch.cuda.is_available()
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_mean_macro_f1": [],
        "val_humour_f1": [],
        "val_sarcasm_f1": [],
        "val_offensive_f1": [],
        "val_motivational_f1": [],
        "val_sentiment_f1": [],
    }

    best_score = -float("inf")
    patience_counter = 0

    print(f"\n[INFO] Starting 5-Task Multi-Task Training on {device}...")
    print(f"[INFO] Epochs: {config.num_epochs} | Batch Size: {config.batch_size} | LR: {config.learning_rate}")

    for epoch in range(1, config.num_epochs + 1):
        model.train()
        epoch_loss = 0.0
        batches = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{config.num_epochs} [Train]")
        for batch in pbar:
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

            optimizer.zero_grad()

            with torch.amp.autocast('cuda', enabled=use_amp):
                outputs = model(images, input_ids, attention_mask=attention_mask)
                loss, loss_dict = criterion(outputs, targets)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += loss_dict["total_loss"]
            batches += 1

            pbar.set_postfix({
                "loss": f"{loss_dict['total_loss']:.4f}",
                "h_loss": f"{loss_dict['humour_loss']:.3f}",
                "o_loss": f"{loss_dict['offensive_loss']:.3f}",
            })

        scheduler.step()
        avg_train_loss = epoch_loss / max(1, batches)

        # Validation
        val_losses, all_metrics, mean_f1 = validate_epoch(
            model, val_loader, criterion, device, config
        )

        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(val_losses["val_loss"])
        history["val_mean_macro_f1"].append(mean_f1)
        history["val_humour_f1"].append(all_metrics["humour"]["f1_macro"])
        history["val_sarcasm_f1"].append(all_metrics["sarcasm"]["f1_macro"])
        history["val_offensive_f1"].append(all_metrics["offensive"]["f1_macro"])
        history["val_motivational_f1"].append(all_metrics["motivational"]["f1_macro"])
        history["val_sentiment_f1"].append(all_metrics["overall_sentiment"]["f1_macro"])

        print(
            f"Epoch {epoch}/{config.num_epochs} - "
            f"Train Loss: {avg_train_loss:.4f} | Val Loss: {val_losses['val_loss']:.4f} | "
            f"Joint Macro F1: {mean_f1:.4f} "
            f"[H: {all_metrics['humour']['f1_macro']:.3f}, S: {all_metrics['sarcasm']['f1_macro']:.3f}, "
            f"O: {all_metrics['offensive']['f1_macro']:.3f}, M: {all_metrics['motivational']['f1_macro']:.3f}, "
            f"Sent: {all_metrics['overall_sentiment']['f1_macro']:.3f}]"
        )

        # Checkpoint saving on improvement
        if mean_f1 > best_score:
            best_score = mean_f1
            patience_counter = 0
            checkpoint = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_score": mean_f1,
                "config": config.to_dict(),
                "label_mappings": config.label_mappings,
                "history": history,
            }
            torch.save(checkpoint, config.best_checkpoint_path)
            print(f"[*] Best model saved to {config.best_checkpoint_path} (Joint Macro F1: {mean_f1:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= config.early_stopping_patience:
                print(f"[!] Early stopping triggered at epoch {epoch} (Patience: {config.early_stopping_patience})")
                break

    # Save training history json
    with open(config.results_dir / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    return history
