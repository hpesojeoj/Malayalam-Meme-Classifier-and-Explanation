"""
Reproducibility and Random Seeding Module
Ensures deterministic execution across Python, NumPy, PyTorch, and CUDA.
"""

import os
import random
import numpy as np

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


def set_seed(seed: int = 42, deterministic_cudnn: bool = True) -> int:
    """
    Sets random seeds for reproducibility across all libraries.

    Args:
        seed (int): The integer random seed value. Default is 42.
        deterministic_cudnn (bool): Whether to enforce deterministic CUDA operations.

    Returns:
        int: The seed that was set.
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)

    if TORCH_AVAILABLE:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            if deterministic_cudnn:
                torch.backends.cudnn.deterministic = True
                torch.backends.cudnn.benchmark = False

    return seed


def get_device(requested_device: str = "auto"):
    """
    Resolves execution device (CPU or CUDA).

    Args:
        requested_device (str): 'auto', 'cuda', or 'cpu'.

    Returns:
        torch.device or str: The active PyTorch device.
    """
    if not TORCH_AVAILABLE:
        return "cpu"

    if requested_device == "cuda":
        if torch.cuda.is_available():
            return torch.device("cuda")
        print("[WARNING] CUDA requested but unavailable. Falling back to CPU.")
        return torch.device("cpu")
    elif requested_device == "cpu":
        return torch.device("cpu")
    else:  # 'auto'
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
