"""
Focal Multi-Task Loss Module
Calculates focal loss across all 5 tasks (Humour, Sarcasm, Offensive, Irony, Emotion).
Focal Loss down-weights easy, well-classified examples (e.g. obvious binary non-offensive)
and concentrates gradients on hard ambiguous examples (such as fine-grained 6-class emotions).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional


class FocalLoss(nn.Module):
    """
    Multi-Class and Binary Focal Loss with ignore_index=-100 support.
    FL = -alpha_t * (1 - p_t)^gamma * log(p_t)
    """

    def __init__(self, gamma: float = 2.0, alpha: Optional[torch.Tensor] = None, ignore_index: int = -100):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        valid_mask = (targets != self.ignore_index)
        if valid_mask.sum() == 0:
            return torch.tensor(0.0, device=logits.device, requires_grad=True)

        valid_logits = logits[valid_mask]
        valid_targets = targets[valid_mask]

        ce_loss = F.cross_entropy(valid_logits, valid_targets, reduction="none")
        pt = torch.exp(-ce_loss)  # probability of true class
        focal_loss = ((1.0 - pt) ** self.gamma) * ce_loss

        if self.alpha is not None:
            alpha_tensor = self.alpha.to(valid_logits.device)
            alpha_t = alpha_tensor[valid_targets]
            focal_loss = alpha_t * focal_loss

        return focal_loss.mean()


class MaskedMultiTaskLoss(nn.Module):
    """
    5-Task Multi-Task Loss with Focal Loss and priority weighting for 6-class Emotion and Irony.
    """

    def __init__(
        self,
        humour_weight: float = 1.0,
        sarcasm_weight: float = 1.0,
        offensive_weight: float = 1.0,
        motivational_weight: float = 1.5,
        sentiment_weight: float = 2.0,
        gamma: float = 2.0,
    ):
        super().__init__()
        self.humour_weight = humour_weight
        self.sarcasm_weight = sarcasm_weight
        self.offensive_weight = offensive_weight
        self.motivational_weight = motivational_weight
        self.sentiment_weight = sentiment_weight

        self.focal_loss = FocalLoss(gamma=gamma, ignore_index=-100)

    def forward(
        self,
        logits: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        loss_h = self.focal_loss(logits["humour_logits"], targets["humour"])
        loss_s = self.focal_loss(logits["sarcasm_logits"], targets["sarcasm"])
        loss_o = self.focal_loss(logits["offensive_logits"], targets["offensive"])
        loss_m = self.focal_loss(logits["motivational_logits"], targets["motivational"])
        loss_sent = self.focal_loss(logits["sentiment_logits"], targets["sentiment"])

        total_loss = (
            self.humour_weight * loss_h
            + self.sarcasm_weight * loss_s
            + self.offensive_weight * loss_o
            + self.motivational_weight * loss_m
            + self.sentiment_weight * loss_sent
        )

        loss_dict = {
            "total_loss": total_loss.item(),
            "humour_loss": loss_h.item(),
            "sarcasm_loss": loss_s.item(),
            "offensive_loss": loss_o.item(),
            "motivational_loss": loss_m.item(),
            "sentiment_loss": loss_sent.item(),
        }

        return total_loss, loss_dict
