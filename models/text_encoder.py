"""
Malayalam Text Encoder Module
Utilizes Google MuRIL (Multilingual Representations for Indian Languages) or multilingual BERT.
Extracts fixed-dimensional sentence-level representations via [CLS] token or mean pooling.
"""

import torch
import torch.nn as nn
from typing import Optional, Dict, Any

try:
    from transformers import AutoModel, AutoTokenizer, AutoConfig
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False


class MalayalamTextEncoder(nn.Module):
    """
    MuRIL-based text encoder producing dense vector embeddings for Malayalam text.
    """

    def __init__(
        self,
        model_name: str = "google/muril-base-cased",
        freeze_backbone: bool = False,
        pooling: str = "cls",  # "cls" or "mean"
        output_dim: int = 768,
    ):
        super().__init__()
        self.model_name = model_name
        self.pooling = pooling
        self.output_dim = output_dim

        if TRANSFORMERS_AVAILABLE:
            try:
                # Load configuration and weights
                self.config = AutoConfig.from_pretrained(model_name)
                self.transformer = AutoModel.from_pretrained(model_name, config=self.config)
                self.hidden_dim = self.config.hidden_size
            except Exception as e:
                print(f"[WARNING] Could not download/load '{model_name}': {e}. Using simulated transformer for fallback.")
                self._init_fallback(output_dim)
        else:
            self._init_fallback(output_dim)

        if freeze_backbone and hasattr(self, "transformer"):
            for param in self.transformer.parameters():
                param.requires_grad = False

        # Projection if needed
        if self.hidden_dim != output_dim:
            self.projection = nn.Linear(self.hidden_dim, output_dim)
        else:
            self.projection = nn.Identity()

    def _init_fallback(self, dim: int):
        self.hidden_dim = dim
        self.transformer = None
        self.embedding = nn.Embedding(32000, dim)
        self.encoder_layer = nn.TransformerEncoderLayer(d_model=dim, nhead=8, batch_first=True)
        self.encoder = nn.TransformerEncoder(self.encoder_layer, num_layers=2)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass producing [batch_size, output_dim] embedding.
        """
        if self.transformer is not None:
            outputs = self.transformer(input_ids=input_ids, attention_mask=attention_mask)
            last_hidden_state = outputs.last_hidden_state  # [batch, seq_len, hidden_dim]

            if self.pooling == "cls":
                pooled = last_hidden_state[:, 0, :]
            else:  # mean pooling
                if attention_mask is not None:
                    mask_expanded = attention_mask.unsqueeze(-1).expand_as(last_hidden_state).float()
                    sum_embeddings = torch.sum(last_hidden_state * mask_expanded, 1)
                    sum_mask = torch.clamp(mask_expanded.sum(1), min=1e-9)
                    pooled = sum_embeddings / sum_mask
                else:
                    pooled = last_hidden_state.mean(dim=1)
        else:
            # Fallback transformer forward
            x = self.embedding(input_ids)
            mask = (attention_mask == 0) if attention_mask is not None else None
            encoded = self.encoder(x, src_key_padding_mask=mask)
            pooled = encoded[:, 0, :]

        return self.projection(pooled)
