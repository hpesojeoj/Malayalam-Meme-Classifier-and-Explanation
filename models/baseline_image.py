"""
Baseline Model B: Image-Only Architecture (5 Tasks)
Uses Meme Image directly through Vision Transformer into the 5 classification heads.
"""

import torch
import torch.nn as nn
from typing import Dict

from models.image_encoder import VisionTransformerEncoder


class ImageOnlyBaseline(nn.Module):
    """Image-only baseline across all 5 tasks."""

    def __init__(
        self,
        num_humour_classes: int = 4,
        num_sarcasm_classes: int = 4,
        num_offensive_classes: int = 4,
        num_motivational_classes: int = 2,
        num_sentiment_classes: int = 5,
        vision_model_name: str = "google/vit-base-patch16-224",
        hidden_dim: int = 768,
        dropout_prob: float = 0.3,
    ):
        super().__init__()
        self.encoder = VisionTransformerEncoder(
            model_name=vision_model_name,
            output_dim=hidden_dim,
        )

        self.humour_head = nn.Linear(hidden_dim, num_humour_classes)
        self.sarcasm_head = nn.Linear(hidden_dim, num_sarcasm_classes)
        self.offensive_head = nn.Linear(hidden_dim, num_offensive_classes)
        self.motivational_head = nn.Linear(hidden_dim, num_motivational_classes)
        self.sentiment_head = nn.Linear(hidden_dim, num_sentiment_classes)

    def forward(self, images: torch.Tensor) -> Dict[str, torch.Tensor]:
        features = self.encoder(images)
        return {
            "humour_logits": self.humour_head(features),
            "sarcasm_logits": self.sarcasm_head(features),
            "offensive_logits": self.offensive_head(features),
            "motivational_logits": self.motivational_head(features),
            "sentiment_logits": self.sentiment_head(features),
            "features": features,
        }
