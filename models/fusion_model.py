"""
Cross-Attention Gated Multimodal Feature Fusion Module
Combines dense text representations (MuRIL) and image representations (ViT)
via:
1. Feature projection into a shared embedding dimension
2. Bi-directional Multi-Head Cross-Attention (Text-to-Image & Image-to-Text)
3. Dynamic Sigmoid Gating: learns per-sample weight g in [0, 1] to filter visual/textual noise
4. Residual connection, LayerNorm, and non-linear projection
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossAttentionGatedFusion(nn.Module):
    """
    Cross-Attention Gated Multimodal Fusion.
    Allows text tokens to query visual regions and visual tokens to query textual keywords,
    controlled by a dynamic gating unit to prevent modality interference.
    """

    def __init__(
        self,
        text_dim: int = 768,
        image_dim: int = 768,
        fusion_dim: int = 512,
        dropout_prob: float = 0.3,
        num_heads: int = 8,
    ):
        super().__init__()
        self.fusion_dim = fusion_dim

        # Linear projections to common fusion dimension
        self.text_proj = nn.Sequential(
            nn.Linear(text_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout_prob),
        )

        self.image_proj = nn.Sequential(
            nn.Linear(image_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout_prob),
        )

        # Multi-Head Cross-Attention: Text queries Image
        self.cross_attn_text = nn.MultiheadAttention(
            embed_dim=fusion_dim,
            num_heads=num_heads,
            dropout=dropout_prob,
            batch_first=True,
        )

        # Multi-Head Cross-Attention: Image queries Text
        self.cross_attn_image = nn.MultiheadAttention(
            embed_dim=fusion_dim,
            num_heads=num_heads,
            dropout=dropout_prob,
            batch_first=True,
        )

        # Dynamic Gating Network: computes sample-wise balance g in [0, 1]
        self.gate_fc = nn.Sequential(
            nn.Linear(fusion_dim * 2, fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout_prob),
            nn.Linear(fusion_dim, fusion_dim),
            nn.Sigmoid(),
        )

        # Final projection with residual fusion
        self.final_mlp = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout_prob),
            nn.Linear(fusion_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
        )

    def forward(self, text_features: torch.Tensor, image_features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            text_features: [batch_size, text_dim] or [batch_size, seq_len, text_dim]
            image_features: [batch_size, image_dim] or [batch_size, num_patches, image_dim]
        Returns:
            fused_features: [batch_size, fusion_dim]
        """
        # Ensure 2D (B, D)
        if text_features.dim() == 3:
            text_features = text_features[:, 0, :]
        if image_features.dim() == 3:
            image_features = image_features[:, 0, :]

        # Project to fusion dimension
        t_proj = self.text_proj(text_features)   # (B, fusion_dim)
        i_proj = self.image_proj(image_features) # (B, fusion_dim)

        # Reshape for multi-head attention: (B, 1, fusion_dim)
        t_seq = t_proj.unsqueeze(1)
        i_seq = i_proj.unsqueeze(1)

        # Cross-Attention: Text queries Image
        t_att, _ = self.cross_attn_text(query=t_seq, key=i_seq, value=i_seq)
        t_att = t_att.squeeze(1) + t_proj  # Residual connection

        # Cross-Attention: Image queries Text
        i_att, _ = self.cross_attn_image(query=i_seq, key=t_seq, value=t_seq)
        i_att = i_att.squeeze(1) + i_proj  # Residual connection

        # Compute dynamic gate g in [0, 1]
        gate_input = torch.cat([t_att, i_att], dim=-1) # (B, fusion_dim * 2)
        gate = self.gate_fc(gate_input)                 # (B, fusion_dim)

        # Gated fusion: g weights image cues, (1 - g) weights text cues
        gated_repr = (1.0 - gate) * t_att + gate * i_att

        # Final non-linear refinement
        fused = self.final_mlp(gated_repr) + gated_repr
        return fused


# Backward compatibility alias
MultimodalFusion = CrossAttentionGatedFusion
