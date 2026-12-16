"""
Computer Vision Image Preprocessing Module
Provides PyTorch transform pipelines for Vision Transformer (ViT) and EfficientNet:
RGB conversion, standard 224x224 resizing, ImageNet normalization, and
conservative training augmentations that preserve text legibility.
"""

from typing import Tuple
from PIL import Image
import torchvision.transforms as T


def get_image_transforms(
    image_size: int = 224,
    is_training: bool = False,
) -> T.Compose:
    """
    Returns image transform pipeline.

    Args:
        image_size (int): Target square dimension (224 for ViT).
        is_training (bool): If True, applies mild data augmentations.
                            Avoids aggressive distortion or flipping that makes text illegible.

    Returns:
        torchvision.transforms.Compose: Composed transform.
    """
    # Standard ImageNet normalization parameters used by pretrained ViT
    IMAGENET_MEAN = [0.485, 0.456, 0.406]
    IMAGENET_STD = [0.229, 0.224, 0.225]

    if is_training:
        transform = T.Compose([
            T.Resize((image_size, image_size), interpolation=T.InterpolationMode.BICUBIC),
            # Mild color jitter to simulate lighting variations without masking text
            T.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.05),
            # Mild rotation (+/- 5 degrees) so text remains readable
            T.RandomRotation(degrees=5),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
    else:
        transform = T.Compose([
            T.Resize((image_size, image_size), interpolation=T.InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

    return transform


def load_and_preprocess_image(
    image_path: str,
    image_size: int = 224,
) -> Tuple[Image.Image, Any]:
    """
    Loads an image from disk, validates format, converts to RGB,
    and returns both the PIL Image and the normalized tensor.
    """
    pil_img = Image.open(image_path).convert("RGB")
    transform = get_image_transforms(image_size=image_size, is_training=False)
    tensor_img = transform(pil_img)
    return pil_img, tensor_img
