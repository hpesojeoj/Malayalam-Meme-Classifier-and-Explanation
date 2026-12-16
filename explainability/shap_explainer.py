"""
SHAP (SHapley Additive exPlanations) Module
Computes feature attributions across any of the 5 tasks:
Humour, Sarcasm, Offensive, Motivational, and Overall Sentiment.
"""

from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
import torch
import torch.nn.functional as F

from utils.visualization import plot_attribution_bar


class MalayalamMemeShapExplainer:
    """
    SHAP Explainer calculating marginal Shapley value contributions across 5 tasks.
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

        self.id_mappings = {
            task: {idx: lbl for lbl, idx in mapping.items()}
            for task, mapping in label_mappings.items()
        }

    def _predict_prob(
        self,
        texts: List[str],
        image_tensor: torch.Tensor,
        task: str = "humour",
        cached_image_features: Optional[torch.Tensor] = None,
        batch_size: int = 64,
    ) -> np.ndarray:
        self.model.eval()
        if not texts:
            return np.empty((0, 0))

        if cached_image_features is None:
            with torch.no_grad():
                cached_image_features = self.model.image_encoder(image_tensor.to(self.device))

        all_probs = []
        for start_idx in range(0, len(texts), batch_size):
            chunk_texts = texts[start_idx : start_idx + batch_size]
            b_size = len(chunk_texts)

            if self.tokenizer is not None:
                encoded = self.tokenizer(
                    chunk_texts,
                    padding=True,
                    truncation=True,
                    max_length=self.max_seq_length,
                    return_tensors="pt",
                )
                input_ids = encoded["input_ids"].to(self.device)
                attention_mask = encoded["attention_mask"].to(self.device)
            else:
                input_ids = torch.zeros((b_size, self.max_seq_length), dtype=torch.long, device=self.device)
                attention_mask = torch.ones((b_size, self.max_seq_length), dtype=torch.long, device=self.device)

            with torch.no_grad():
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    image_features=cached_image_features,
                )
                logit_key = f"{task}_logits" if f"{task}_logits" in outputs else (
                    "sentiment_logits" if task == "overall_sentiment" else "humour_logits"
                )
                probs = F.softmax(outputs[logit_key], dim=-1).cpu().numpy()
                all_probs.append(probs)

        return np.vstack(all_probs)

    def explain(
        self,
        text: str,
        image_tensor: torch.Tensor,
        task: str = "humour",
        target_class_idx: Optional[int] = None,
        output_dir: Optional[Path] = None,
        max_evals: int = 1000,
    ) -> Dict[str, Any]:
        """
        Computes SHAP values for the specified task with high-throughput batched evaluations.
        """
        words = text.split()
        if not words:
            return {
                "task": task,
                "target_class": "N/A",
                "attributions": [],
                "base_value": 0.0,
                "chart_path": None,
                "disclaimer": "Feature attribution only. Does not prove causality.",
            }

        task_id2label = self.id_mappings.get(task, {})

        # Precompute visual representation once
        with torch.no_grad():
            cached_image_features = self.model.image_encoder(image_tensor.to(self.device))

        full_probs = self._predict_prob(
            [text], image_tensor, task=task, cached_image_features=cached_image_features
        )[0]
        if target_class_idx is None:
            target_class_idx = int(np.argmax(full_probs))

        target_name = task_id2label.get(target_class_idx, str(target_class_idx))
        n_words = len(words)
        rng = np.random.default_rng(42)

        empty_prob = self._predict_prob(
            ["[PAD]"], image_tensor, task=task, cached_image_features=cached_image_features
        )[0][target_class_idx]

        # Permutation-sampling Shapley estimator (Strumbelj & Kononenko, 2014).
        # Each permutation adds words one at a time; the change in target
        # probability when word i joins is one sample of its marginal
        # contribution. Averaging over permutations gives an unbiased Shapley
        # estimate. Antithetic (reversed) permutations reduce variance.
        # Each permutation costs n_words + 1 evaluations (prefix 0 is shared).
        max_evals = max(int(max_evals), 2 * (n_words + 1))
        n_perms = max(2, max_evals // (n_words + 1))
        if n_perms % 2:
            n_perms += 1

        def text_of(idx_set):
            kept = sorted(idx_set)
            return " ".join(words[j] for j in kept) if kept else "[PAD]"

        perms = []
        for _ in range(n_perms // 2):
            perm = rng.permutation(n_words)
            perms.append(perm)
            perms.append(perm[::-1].copy())

        # Deduplicate coalition texts to save forward passes
        text_index: Dict[str, int] = {}
        eval_texts: List[str] = []
        perm_prefix_ids = []
        for perm in perms:
            ids = []
            for k in range(n_words + 1):
                t = text_of(perm[:k])
                if t not in text_index:
                    text_index[t] = len(eval_texts)
                    eval_texts.append(t)
                ids.append(text_index[t])
            perm_prefix_ids.append(ids)

        probs = self._predict_prob(
            eval_texts, image_tensor, task=task, cached_image_features=cached_image_features, batch_size=64
        )[:, target_class_idx]

        contrib_sum = np.zeros(n_words)
        for perm, ids in zip(perms, perm_prefix_ids):
            for k, word_idx in enumerate(perm):
                contrib_sum[word_idx] += probs[ids[k + 1]] - probs[ids[k]]
        shap_values = contrib_sum / len(perms)

        attributions = [(words[i], float(shap_values[i])) for i in range(n_words)]
        attributions.sort(key=lambda x: abs(x[1]), reverse=True)

        chart_path = None
        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            chart_file = output_dir / f"shap_{task}_{target_name.lower()}_chart.png"
            tokens = [item[0] for item in attributions]
            weights = [item[1] for item in attributions]
            plot_attribution_bar(
                tokens,
                weights,
                f"SHAP Values for {target_name} ({task.replace('_', ' ').title()})",
                chart_file,
            )
            chart_path = str(chart_file)

        return {
            "task": task,
            "target_class": target_name,
            "target_class_idx": target_class_idx,
            "target_probability": float(full_probs[target_class_idx]),
            "base_value": float(empty_prob),
            "attributions": attributions,
            "chart_path": chart_path,
            "disclaimer": "SHAP provides model feature attribution, not guaranteed real-world causality.",
        }
