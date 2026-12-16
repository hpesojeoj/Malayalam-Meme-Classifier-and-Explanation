"""
5-Task Multi-Task Multimodal Classification Model
Unifies:
1. Vision Transformer (ViT)
2. MuRIL Text Transformer
3. Feature Fusion Layer
4. Humour Head (2 classes: No/Yes)
5. Sarcasm Head (2 classes: No/Yes)
6. Offensive Head (2 classes: No/Yes)
7. Motivational Head = Irony (2 classes: No/Yes)
8. Overall Sentiment Head = Emotion (6 classes: Happy/Neutral/Angry/Sad/Surprise/Fear)
(Class counts come from utils/config.py; the constructor defaults below are placeholders.)
"""

import torch
import torch.nn as nn
from typing import Dict, Any, Optional

from models.text_encoder import MalayalamTextEncoder
from models.image_encoder import VisionTransformerEncoder
from models.fusion_model import MultimodalFusion


class MalayalamMemeMultiTaskModel(nn.Module):
    """
    5-Task Multi-Task Multimodal Network.
    Feeds a shared multimodal representation into 5 classification heads.
    """

    def __init__(
        self,
        num_humour_classes: int = 4,
        num_sarcasm_classes: int = 4,
        num_offensive_classes: int = 4,
        num_motivational_classes: int = 2,
        num_sentiment_classes: int = 5,
        text_model_name: str = "google/muril-base-cased",
        vision_model_name: str = "google/vit-base-patch16-224",
        text_dim: int = 768,
        image_dim: int = 768,
        fusion_dim: int = 512,
        dropout_prob: float = 0.3,
        freeze_text: bool = False,
        freeze_vision: bool = False,
    ):
        super().__init__()

        # Encoders
        self.text_encoder = MalayalamTextEncoder(
            model_name=text_model_name,
            freeze_backbone=freeze_text,
            output_dim=text_dim,
        )
        self.image_encoder = VisionTransformerEncoder(
            model_name=vision_model_name,
            freeze_backbone=freeze_vision,
            output_dim=image_dim,
        )

        # Multimodal Fusion
        self.fusion = MultimodalFusion(
            text_dim=text_dim,
            image_dim=image_dim,
            fusion_dim=fusion_dim,
            dropout_prob=dropout_prob,
        )

        # 5 Task-Specific Heads
        self.humour_head = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout_prob),
            nn.Linear(fusion_dim // 2, num_humour_classes),
        )

        self.sarcasm_head = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout_prob),
            nn.Linear(fusion_dim // 2, num_sarcasm_classes),
        )

        self.offensive_head = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout_prob),
            nn.Linear(fusion_dim // 2, num_offensive_classes),
        )

        self.motivational_head = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout_prob),
            nn.Linear(fusion_dim // 2, num_motivational_classes),
        )

        self.sentiment_head = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout_prob),
            nn.Linear(fusion_dim // 2, num_sentiment_classes),
        )

    def forward(
        self,
        images: Optional[torch.Tensor] = None,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        image_features: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Executes forward pass returning logits for all 5 tasks and feature representations.
        Supports caching image_features to avoid recomputing the Vision Transformer during XAI text perturbations.
        """
        text_features = self.text_encoder(input_ids, attention_mask=attention_mask)
        if image_features is None:
            if images is None:
                raise ValueError("Must provide either images or precomputed image_features")
            image_features = self.image_encoder(images)
        elif image_features.shape[0] != text_features.shape[0]:
            image_features = image_features.expand(text_features.shape[0], -1)

        fused_features = self.fusion(text_features, image_features)

        return {
            "humour_logits": self.humour_head(fused_features),
            "sarcasm_logits": self.sarcasm_head(fused_features),
            "offensive_logits": self.offensive_head(fused_features),
            "motivational_logits": self.motivational_head(fused_features),
            "sentiment_logits": self.sentiment_head(fused_features),
            "fused_features": fused_features,
            "text_features": text_features,
            "image_features": image_features,
        }
