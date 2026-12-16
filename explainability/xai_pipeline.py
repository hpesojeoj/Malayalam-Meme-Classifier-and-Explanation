"""
Shared explainability training + evaluation pipeline.

Used by both train_model.py (full pipeline) and train_explainer.py
(retrain / re-evaluate only the explainability stage from best_model.pth).

1. compute_cue_map     - gradient x input cue words for every meme (grounding for T5)
2. evaluate_xai        - explanation alignment (BLEU/ROUGE/semantic) + faithfulness
                         deletion tests for all 5 tasks with random baselines
"""

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

from preprocessing.image_preprocessing import get_image_transforms
from explainability.explanation_engine import ALL_TASKS, MultimodalExplainabilityEngine, _task_key


def _load_eval_image(path: str, transform) -> torch.Tensor:
    try:
        return transform(Image.open(path).convert("RGB")).unsqueeze(0)
    except Exception:
        return torch.zeros(1, 3, 224, 224)


def compute_cue_map(
    engine: MultimodalExplainabilityEngine,
    samples: List[Dict[str, Any]],
    image_size: int = 224,
    k: int = 3,
    max_length: int = 64,
    desc: str = "Cue words",
) -> Dict[str, List[str]]:
    """Returns {image_name: top-k words driving the model's joint 5-task prediction}."""
    transform = get_image_transforms(image_size=image_size, is_training=False)
    cue_map: Dict[str, List[str]] = {}
    for item in tqdm(samples, desc=desc):
        text = item.get("primary_text") or ""
        if not text.strip():
            cue_map[item["image_name"]] = []
            continue
        img = _load_eval_image(item["image_path"], transform)
        try:
            cue_map[item["image_name"]] = engine.cue_words(text, img, k=k, max_length=max_length)
        except Exception as e:
            print(f"[XAI] Cue extraction failed for {item['image_name']}: {e}")
            cue_map[item["image_name"]] = []
    return cue_map


def _predicted_labels(outputs: Dict[str, torch.Tensor], config: Any) -> Dict[str, Dict[str, str]]:
    label_lists = {
        "humour": config.humour_labels,
        "sarcasm": config.sarcasm_labels,
        "offensive": config.offensive_labels,
        "motivational": config.motivational_labels,
        "overall_sentiment": config.sentiment_labels,
    }
    preds = {}
    for task, labels in label_lists.items():
        idx = int(outputs[_task_key(task)][0].argmax().item())
        preds[task] = {"label": labels[idx] if idx < len(labels) else str(idx)}
    return preds


def _mean(xs: List[float]) -> float:
    return round(float(np.mean(xs)), 4) if xs else 0.0


def evaluate_xai(
    engine: MultimodalExplainabilityEngine,
    test_ds: Any,
    config: Any,
    max_samples: Optional[int] = None,
    tasks: Optional[List[str]] = None,
    n_random: int = 3,
) -> Dict[str, Any]:
    """
    Evaluates the explainability stack on the held-out test set.

    - Alignment: T5 explanation (grounded on predicted labels + cue words) vs human Explanation.
    - Faithfulness: for each task, token-deletion (gradient x input, [MASK]) and Grad-CAM
      patch-masking drops, each compared against random deletions of the same size.
    """
    model = engine.model
    device = engine.device
    tasks = tasks or ALL_TASKS
    n = len(test_ds) if max_samples is None else min(len(test_ds), max_samples)

    bleu, r1, rl, sem = [], [], [], []
    samples_out = []
    tok = {t: {"attributed": [], "random": [], "gain": []} for t in tasks}
    vis = {t: {"attributed": [], "random": [], "gain": []} for t in tasks}

    model.eval()
    for i in tqdm(range(n), desc="XAI evaluation"):
        item = test_ds[i]
        meta = test_ds.samples[i]
        img = item["image"].unsqueeze(0).to(device)
        ids = item["input_ids"].unsqueeze(0).to(device)
        att = item["attention_mask"].unsqueeze(0).to(device)

        # ---- Explanation alignment ----
        gt = meta.get("explanation", "")
        if gt:
            with torch.no_grad():
                out = model(img, ids, attention_mask=att)
            preds = _predicted_labels(out, config)
            cues = engine.cue_words(meta.get("primary_text", ""), img, k=3, max_length=config.max_seq_length)
            res = engine.synthesize_explanation(
                predictions=preds,
                text=meta.get("text_ocr", "") or meta.get("primary_text", ""),
                translation=meta.get("translation", ""),
                top_tokens=cues,
                ground_truth_explanation=gt,
            )
            m = res.get("metrics", {})
            if "bleu_1" in m:
                bleu.append(m["bleu_1"])
                r1.append(m["rouge1_f1"])
                rl.append(m["rougel_f1"])
                sem.append(m.get("semantic_similarity", 0.0))
            if len(samples_out) < 5:
                samples_out.append({
                    "image_name": meta["image_name"],
                    "cue_words": cues,
                    "synthesized_explanation": res["synthesized_explanation"],
                    "ground_truth_explanation": gt,
                    "bleu_1": m.get("bleu_1", 0.0),
                    "rouge1_f1": m.get("rouge1_f1", 0.0),
                    "rougel_f1": m.get("rougel_f1", 0.0),
                })

        # ---- Faithfulness, every task ----
        for t in tasks:
            td = engine.evaluate_token_faithfulness(img, ids, att, task=t, top_k=5, n_random=n_random, seed=i)
            vd = engine.evaluate_visual_faithfulness(img, ids, att, task=t, mask_ratio=0.25, n_random=n_random, seed=i)
            for k in ("attributed", "random", "gain"):
                tok[t][k].append(td[k])
                vis[t][k].append(vd[k])

    def summarise(store):
        per_task = {t: {k: _mean(v) for k, v in store[t].items()} for t in tasks}
        overall = {k: _mean([x for t in tasks for x in store[t][k]]) for k in ("attributed", "random", "gain")}
        return per_task, overall

    tok_task, tok_all = summarise(tok)
    vis_task, vis_all = summarise(vis)

    return {
        "engine": "Multimodal Explainability & Reasoning Engine (T5 + Grad-CAM + Gradient/LIME/SHAP)",
        "attribution_methods": ["Grad-CAM", "LIME", "SHAP", "Gradient x Input"],
        "explainer_model": getattr(config, "explainer_base_model", None),
        "n_test_samples": n,
        "n_samples_with_explanation": len(bleu),
        "metrics": {
            # Mean drop in predicted-class probability when the top-5 attributed tokens are [MASK]ed
            "mean_token_attribution_faithfulness": tok_all["attributed"],
            "mean_token_random_baseline": tok_all["random"],
            "mean_token_faithfulness_gain": tok_all["gain"],
            # Mean drop when the top-25% Grad-CAM patches are masked
            "mean_visual_attribution_faithfulness": vis_all["attributed"],
            "mean_visual_random_baseline": vis_all["random"],
            "mean_visual_faithfulness_gain": vis_all["gain"],
            "mean_bleu_1_alignment": _mean(bleu),
            "mean_rouge_1_f1_alignment": _mean(r1),
            "mean_rouge_l_f1_alignment": _mean(rl),
            "mean_semantic_similarity": _mean(sem),
        },
        "faithfulness_per_task": {
            "token": tok_task,
            "visual": vis_task,
        },
        "notes": {
            "faithfulness": "Drops are signed (can be negative). gain = attributed - random; "
                            "gain > 0 means the attribution beats random deletion.",
            "semantic_similarity": "MuRIL cosine similarity is known to be inflated (anisotropic embeddings); "
                                   "prefer BLEU/ROUGE until a sentence-level similarity model is used.",
        },
        "sample_reasoning_outputs": samples_out,
    }


def print_xai_summary(xai: Dict[str, Any]) -> None:
    m = xai["metrics"]
    print(f"    - Token faithfulness  (attributed / random / gain): "
          f"{m['mean_token_attribution_faithfulness']:.4f} / {m['mean_token_random_baseline']:.4f} / "
          f"{m['mean_token_faithfulness_gain']:+.4f}")
    print(f"    - Visual faithfulness (attributed / random / gain): "
          f"{m['mean_visual_attribution_faithfulness']:.4f} / {m['mean_visual_random_baseline']:.4f} / "
          f"{m['mean_visual_faithfulness_gain']:+.4f}")
    print(f"    - BLEU-1 / ROUGE-1 / ROUGE-L alignment          : "
          f"{m['mean_bleu_1_alignment']:.4f} / {m['mean_rouge_1_f1_alignment']:.4f} / {m['mean_rouge_l_f1_alignment']:.4f}")
    print(f"    - Semantic similarity (MuRIL cosine, inflated)  : {m['mean_semantic_similarity']:.4f}")
