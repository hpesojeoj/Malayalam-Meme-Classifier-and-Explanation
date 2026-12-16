"""
Vision Encoder Module
Utilizes a pretrained Vision Transformer (ViT) or TorchVision ViT.
Generates fixed-dimensional visual embeddings from meme images and provides
hook registration for Grad-CAM visual explainability.
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple

try:
    from transformers import ViTModel, ViTConfig
    HF_VIT_AVAILABLE = True
except ImportError:
    HF_VIT_AVAILABLE = False

try:
    import torchvision.models as tv_models
    TORCHVISION_AVAILABLE = True
except ImportError:
    TORCHVISION_AVAILABLE = False


class VisionTransformerEncoder(nn.Module):
    """
    Vision Transformer (ViT) encoder producing dense visual representations.
    Exposes feature maps and hooks required for Grad-CAM attribution.
    """

    def __init__(
        self,
        model_name: str = "google/vit-base-patch16-224",
        freeze_backbone: bool = False,
        output_dim: int = 768,
    ):
        super().__init__()
        self.model_name = model_name
        self.output_dim = output_dim
        self.vit = None
        self.backend = "none"

        # Try Hugging Face ViT first
        if HF_VIT_AVAILABLE:
            try:
                self.config = ViTConfig.from_pretrained(model_name)
                self.vit = ViTModel.from_pretrained(model_name, config=self.config)
                self.hidden_dim = self.config.hidden_size
                self.backend = "hf"
            except Exception as e:
                print(f"[INFO] Hugging Face ViT download deferred/fallback: {e}")

        # Try TorchVision ViT if HF not loaded
        if self.vit is None and TORCHVISION_AVAILABLE:
            try:
                weights = tv_models.ViT_B_16_Weights.DEFAULT
                self.vit = tv_models.vit_b_16(weights=weights)
                self.hidden_dim = self.vit.heads.head.in_features
                self.vit.heads = nn.Identity()  # remove classifier head
                self.backend = "torchvision"
            except Exception as e:
                print(f"[INFO] Torchvision ViT fallback: {e}")

        # Architectural fallback for offline/isolated tests
        if self.vit is None:
            self._init_fallback(output_dim)

        if freeze_backbone:
            for param in self.parameters():
                param.requires_grad = False

        if self.hidden_dim != output_dim:
            self.projection = nn.Linear(self.hidden_dim, output_dim)
        else:
            self.projection = nn.Identity()

        # Hooks storage for Grad-CAM
        self.gradients = None
        self.activations = None

    def _init_fallback(self, dim: int):
        self.backend = "fallback"
        self.hidden_dim = dim
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.fc = nn.Linear(128, dim)

    def hook_activations(self, module, input, output):
        self.activations = output

    def hook_gradients(self, module, grad_in, grad_out):
        self.gradients = grad_out[0]

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        Forward pass yielding [batch_size, output_dim] image feature vector.
        """
        if self.backend == "hf":
            outputs = self.vit(pixel_values=images)
            # ViT pooled output or class token
            cls_repr = outputs.last_hidden_state[:, 0, :]
            features = self.projection(cls_repr)
        elif self.backend == "torchvision":
            features = self.vit(images)
            features = self.projection(features)
        else:
            x = self.maxpool(self.relu(self.bn1(self.conv1(images))))
            feat_map = self.layer1(x)
            pooled = feat_map.view(feat_map.size(0), -1)
            features = self.fc(pooled)

        return features
