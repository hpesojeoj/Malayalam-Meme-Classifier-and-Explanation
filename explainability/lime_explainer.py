"""
LIME (Local Interpretable Model-agnostic Explanations) Module
Explains individual predictions across any of the 5 tasks:
Humour, Sarcasm, Offensive, Motivational, and Overall Sentiment.
Perturbs text tokens while holding the visual representation constant.
"""

from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
import torch
import torch.nn.functional as F

from utils.visualization import plot_attribution_bar

try:
    from lime.lime_text import LimeTextExplainer
    LIME_AVAILABLE = True
except ImportError:
    LIME_AVAILABLE = False


class MalayalamMemeLimeExplainer:
    """
    Multimodal LIME Explainer supporting all 5 annotation tasks.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        tokenizer: Any,
        device: torch.device,
        label_mappings: Dict[str, Dict[str, int]],
        max_seq_length: int = 64,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.label_mappings = label_mappings
        self.max_seq_length = max_seq_length

        # Inverted mapping: task -> id2label
        self.id_mappings = {
            task: {idx: lbl for lbl, idx in mapping.items()}
            for task, mapping in label_mappings.items()
        }

    def _predict_proba_task(
        self,
        texts: List[str],
        image_tensor: torch.Tensor,
        task: str = "humour",
        cached_image_features: Optional[torch.Tensor] = None,
    ) -> np.ndarray:
        """Evaluates batch of perturbed texts for the specified task using cached image features if available."""
        self.model.eval()
        if cached_image_features is None:
            with torch.no_grad():
                cached_image_features = self.model.image_encoder(image_tensor.to(self.device))

        # Evaluate in chunks so large LIME sample counts don't exhaust memory
        chunk_size = 64
        all_probs = []
        for start in range(0, len(texts), chunk_size):
            chunk = texts[start : start + chunk_size]
            n = len(chunk)
            if self.tokenizer is not None:
                encoded = self.tokenizer(
                    chunk,
                    padding=True,
                    truncation=True,
                    max_length=self.max_seq_length,
                    return_tensors="pt",
                )
                input_ids = encoded["input_ids"].to(self.device)
                attention_mask = encoded["attention_mask"].to(self.device)
            else:
                input_ids = torch.zeros((n, self.max_seq_length), dtype=torch.long, device=self.device)
                attention_mask = torch.ones((n, self.max_seq_length), dtype=torch.long, device=self.device)

            with torch.no_grad():
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    image_features=cached_image_features,
                )
                logit_key = f"{task}_logits" if f"{task}_logits" in outputs else (
                    "sentiment_logits" if task == "overall_sentiment" else "humour_logits"
                )
                all_probs.append(F.softmax(outputs[logit_key], dim=-1).cpu().numpy())

        return np.vstack(all_probs)

    def explain(
        self,
        text: str,
        image_tensor: torch.Tensor,
        task: str = "humour",
        target_class_idx: Optional[int] = None,
        num_samples: int = 500,
        output_dir: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """
        Generates LIME word contributions for the selected task.
        """
        words = text.split()
        if not words:
            return {
                "task": task,
                "target_class": "N/A",
                "attributions": [],
                "chart_path": None,
                "raw_text": text,
            }

        task_id2label = self.id_mappings.get(task, {})
        class_names = [task_id2label.get(i, f"Class_{i}") for i in range(len(task_id2label))]

        # Precompute visual representation once
        with torch.no_grad():
            cached_image_features = self.model.image_encoder(image_tensor.to(self.device))

        initial_probs = self._predict_proba_task(
            [text], image_tensor, task=task, cached_image_features=cached_image_features
        )[0]
        if target_class_idx is None:
            target_class_idx = int(np.argmax(initial_probs))

        target_name = task_id2label.get(target_class_idx, str(target_class_idx))
        attributions = []

        if LIME_AVAILABLE:
            try:
                explainer = LimeTextExplainer(
                    split_expression=lambda t: t.split(),
                    class_names=class_names,
                    bow=False,
                    random_state=42,
                )
                predict_fn = lambda batch_texts: self._predict_proba_task(
                    batch_texts, image_tensor, task=task, cached_image_features=cached_image_features
                )
                exp = explainer.explain_instance(
                    text_instance=text,
                    classifier_fn=predict_fn,
                    labels=[target_class_idx],
                    num_features=min(10, len(words)),
                    num_samples=max(50, int(num_samples)),
                )
                attributions = exp.as_list(label=target_class_idx)
            except Exception:
                attributions = self._heuristic_perturbation(
                    text, image_tensor, task, target_class_idx, cached_image_features=cached_image_features
                )
        else:
            attributions = self._heuristic_perturbation(
                text, image_tensor, task, target_class_idx, cached_image_features=cached_image_features
            )

        attributions.sort(key=lambda x: abs(x[1]), reverse=True)

        chart_path = None
        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            chart_file = output_dir / f"lime_{task}_{target_name.lower()}_chart.png"
            tokens = [item[0] for item in attributions]
            weights = [item[1] for item in attributions]
            plot_attribution_bar(
                tokens,
                weights,
                f"LIME Word Attributions for {target_name} ({task.replace('_', ' ').title()})",
                chart_file,
            )
            chart_path = str(chart_file)

        return {
            "task": task,
            "target_class": target_name,
            "target_class_idx": target_class_idx,
            "confidence": float(initial_probs[target_class_idx]),
            "attributions": attributions,
            "chart_path": chart_path,
            "raw_text": text,
        }

    def _heuristic_perturbation(
        self,
        text: str,
        image_tensor: torch.Tensor,
        task: str,
        target_class_idx: int,
        cached_image_features: Optional[torch.Tensor] = None,
    ) -> List[Tuple[str, float]]:
        words = text.split()
        if not words:
            return []
        base_prob = self._predict_proba_task(
            [text], image_tensor, task=task, cached_image_features=cached_image_features
        )[0][target_class_idx]

        sub_texts = []
        for i in range(len(words)):
            sub_words = [w for j, w in enumerate(words) if j != i]
            sub_texts.append(" ".join(sub_words) if sub_words else "[PAD]")

        probs_all = self._predict_proba_task(
            sub_texts, image_tensor, task=task, cached_image_features=cached_image_features
        )
        scores = []
        for i, word in enumerate(words):
            prob_without = probs_all[i][target_class_idx]
            delta = float(base_prob - prob_without)
            scores.append((word, delta))
        return scores
