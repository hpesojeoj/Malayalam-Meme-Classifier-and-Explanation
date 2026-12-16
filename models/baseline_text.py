"""
Baseline Model A: Text-Only Architecture (5 Tasks)
Feeds the meme text (Meme_Text_Original) through MuRIL into the 5 classification heads.
"""

import torch
import torch.nn as nn
from typing import Dict, Optional

from models.text_encoder import MalayalamTextEncoder


class TextOnlyBaseline(nn.Module):
    """Text-only baseline across all 5 tasks."""

    def __init__(
        self,
        num_humour_classes: int = 4,
        num_sarcasm_classes: int = 4,
        num_offensive_classes: int = 4,
        num_motivational_classes: int = 2,
        num_sentiment_classes: int = 5,
        text_model_name: str = "google/muril-base-cased",
        hidden_dim: int = 768,
        dropout_prob: float = 0.3,
    ):
        super().__init__()
        self.encoder = MalayalamTextEncoder(
            model_name=text_model_name,
            output_dim=hidden_dim,
        )

        self.humour_head = nn.Linear(hidden_dim, num_humour_classes)
        self.sarcasm_head = nn.Linear(hidden_dim, num_sarcasm_classes)
        self.offensive_head = nn.Linear(hidden_dim, num_offensive_classes)
        self.motivational_head = nn.Linear(hidden_dim, num_motivational_classes)
        self.sentiment_head = nn.Linear(hidden_dim, num_sentiment_classes)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        features = self.encoder(input_ids, attention_mask=attention_mask)
        return {
            "humour_logits": self.humour_head(features),
            "sarcasm_logits": self.sarcasm_head(features),
            "offensive_logits": self.offensive_head(features),
            "motivational_logits": self.motivational_head(features),
            "sentiment_logits": self.sentiment_head(features),
            "features": features,
        }
