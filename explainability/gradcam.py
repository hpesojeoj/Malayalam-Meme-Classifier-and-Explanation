"""
Grad-CAM Module for 5-Task Meme Model
Generates visual attention heatmaps for any selected task:
Humour, Sarcasm, Offensive, Motivational, and Overall Sentiment.
"""

from pathlib import Path
from typing import Optional, Tuple, Dict, Any
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False


class VisionGradCAM:
    """
    Grad-CAM visualizer supporting all 5 classification heads.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        target_layer: Optional[torch.nn.Module] = None,
        device: Optional[torch.device] = None,
    ):
        self.model = model
        self.device = device or next(model.parameters()).device
        self.target_layer = target_layer

        self.gradients = None
        self.activations = None
        self.hooks = []

        self._register_hooks()

    def _register_hooks(self):
        image_encoder = getattr(self.model, "image_encoder", self.model)
        target = self.target_layer

        if target is None:
            if hasattr(image_encoder, "vit") and hasattr(image_encoder.vit, "encoder"):
                target = image_encoder.vit.encoder.layer[-1].layernorm_before
            elif hasattr(image_encoder, "layer1"):
                target = image_encoder.layer1[-1]
            elif hasattr(image_encoder, "vit") and hasattr(image_encoder.vit, "encoder_norm"):
                target = image_encoder.vit.encoder_norm

        if target is not None:
            h1 = target.register_forward_hook(self._save_activation)
            h2 = target.register_full_backward_hook(self._save_gradient)
            self.hooks.extend([h1, h2])

    def _save_activation(self, module, input, output):
        self.activations = output

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def generate_cam(
        self,
        image_tensor: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        task: str = "humour",
        target_class_idx: Optional[int] = None,
    ) -> np.ndarray:
        """
        Calculates 2D heatmap for the specified task and class index.
        """
        self.model.eval()
        image_tensor = image_tensor.to(self.device)
        input_ids = input_ids.to(self.device)
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)

        image_tensor.requires_grad = True

        outputs = self.model(image_tensor, input_ids, attention_mask=attention_mask)

        logit_key = f"{task}_logits" if f"{task}_logits" in outputs else (
            "sentiment_logits" if task == "overall_sentiment" else "humour_logits"
        )
        logits = outputs[logit_key]

        if target_class_idx is None:
            target_class_idx = int(torch.argmax(logits, dim=-1).item())

        target_score = logits[0, target_class_idx]

        self.model.zero_grad()
        target_score.backward(retain_graph=True)

        if self.activations is not None and self.gradients is not None:
            if len(self.activations.shape) == 3:
                patch_activations = self.activations[0, 1:, :]
                patch_gradients = self.gradients[0, 1:, :]
                weights = torch.mean(patch_gradients, dim=0)
                cam = torch.matmul(patch_activations, weights)
                side = int(np.sqrt(cam.shape[0]))
                cam = cam.reshape(side, side).detach().cpu().numpy()
            elif len(self.activations.shape) == 4:
                weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
                cam = torch.sum(weights * self.activations, dim=1).squeeze(0).detach().cpu().numpy()
            else:
                cam = np.ones((14, 14))
        else:
            grad = image_tensor.grad.data.abs().mean(dim=1).squeeze(0).detach().cpu().numpy()
            cam = grad

        cam = np.maximum(cam, 0)
        if cam.max() > 0:
            cam = cam / cam.max()
        else:
            cam = np.zeros_like(cam)

        return cam

    def overlay_cam(
        self,
        original_image_path: str,
        cam_mask: np.ndarray,
        output_path: Path,
        alpha: float = 0.45,
    ) -> Path:
        orig_img = Image.open(original_image_path).convert("RGB")
        w, h = orig_img.size
        img_np = np.array(orig_img)

        cam_resized = np.array(Image.fromarray((cam_mask * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR))

        if CV2_AVAILABLE:
            heatmap = cv2.applyColorMap(cam_resized, cv2.COLORMAP_JET)
            heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        else:
            heatmap = np.zeros((h, w, 3), dtype=np.uint8)
            heatmap[:, :, 0] = cam_resized
            heatmap[:, :, 2] = 255 - cam_resized

        overlay = (alpha * heatmap + (1 - alpha) * img_np).astype(np.uint8)
        result_pil = Image.fromarray(overlay)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        result_pil.save(output_path)
        return output_path

    def __del__(self):
        for h in self.hooks:
            h.remove()
