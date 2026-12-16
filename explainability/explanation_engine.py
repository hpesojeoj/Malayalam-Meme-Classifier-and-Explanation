"""
Multimodal Explainability and Reasoning Engine
Combines:
1. Feature Attribution: Grad-CAM (Vision), LIME (Text), SHAP (Text)
2. Faithfulness / Fidelity Scoring (Gradient-ranked Token Deletion & Visual Saliency Masking)
3. Fine-Tuned T5 Natural Language Explanation Generation & Human Alignment
   (BLEU-1, ROUGE-1, ROUGE-L, and MuRIL Semantic Similarity)
"""

import re
from pathlib import Path
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW

try:
    from transformers import AutoTokenizer as T5Tokenizer, AutoModelForSeq2SeqLM
    SEQ2SEQ_AVAILABLE = True
except ImportError:
    SEQ2SEQ_AVAILABLE = False


# Maps task names to the model's logit keys / head attribute names
TASK_HEADS = {
    "humour_logits": "humour_head",
    "sarcasm_logits": "sarcasm_head",
    "offensive_logits": "offensive_head",
    "motivational_logits": "motivational_head",
    "sentiment_logits": "sentiment_head",
}
ALL_TASKS = ["humour", "sarcasm", "offensive", "motivational", "overall_sentiment"]


def _task_key(task: str) -> str:
    """'overall_sentiment'/'sentiment' -> 'sentiment_logits', 'humour' -> 'humour_logits', etc."""
    if task in ("overall_sentiment", "sentiment", "emotion"):
        return "sentiment_logits"
    if task in ("irony",):
        return "motivational_logits"
    key = f"{task}_logits"
    return key if key in TASK_HEADS else "sentiment_logits"


def calculate_bleu(reference: str, hypothesis: str) -> float:
    """Calculates n-gram precision BLEU-1 score between reference and hypothesis."""
    ref_tokens = re.findall(r"\w+", reference.lower())
    hyp_tokens = re.findall(r"\w+", hypothesis.lower())
    if not hyp_tokens or not ref_tokens:
        return 0.0
    matches = sum(1 for w in hyp_tokens if w in ref_tokens)
    return matches / len(hyp_tokens)


def calculate_rouge(reference: str, hypothesis: str) -> Dict[str, float]:
    """Calculates ROUGE-1 (unigram) and ROUGE-L (LCS) scores."""
    ref_tokens = re.findall(r"\w+", reference.lower())
    hyp_tokens = re.findall(r"\w+", hypothesis.lower())
    if not hyp_tokens or not ref_tokens:
        return {"rouge1_f1": 0.0, "rougel_f1": 0.0}

    ref_set = set(ref_tokens)
    hyp_set = set(hyp_tokens)
    overlap = len(ref_set.intersection(hyp_set))
    prec = overlap / len(hyp_set) if hyp_set else 0.0
    rec = overlap / len(ref_set) if ref_set else 0.0
    r1_f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    m, n = len(ref_tokens), len(hyp_tokens)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if ref_tokens[i - 1] == hyp_tokens[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    lcs = dp[m][n]
    l_prec = lcs / n if n else 0.0
    l_rec = lcs / m if m else 0.0
    rl_f1 = (2 * l_prec * l_rec / (l_prec + l_rec)) if (l_prec + l_rec) > 0 else 0.0

    return {"rouge1_f1": round(r1_f1, 4), "rougel_f1": round(rl_f1, 4)}


def format_explainer_prompt(
    text: str,
    translation: str,
    humour: str,
    sarcasm: str,
    irony: str,
    offensive: str,
    emotion: str,
    top_tokens: Optional[List[str]] = None,
) -> str:
    """Formats a compact structured prompt for the T5 explanation generator."""
    context = (translation or text or "").strip()
    if len(context) > 160:
        context = context[:157] + "..."
    cues = ", ".join((top_tokens or [])[:3])
    prompt = (
        f"Explain Malayalam meme concisely. "
        f"Text: {context} | Emotion: {emotion} | Humour: {humour} | "
        f"Sarcasm: {sarcasm} | Irony: {irony} | Offensive: {offensive}"
    )
    if cues:
        prompt += f" | Cues: {cues}"
    return prompt


def filter_representable_cues(tokenizer: Any, cues: Optional[List[str]], max_cues: int = 3) -> List[str]:
    """
    Keeps only cue words the explainer's tokenizer can represent without <unk>.
    English-only T5 vocabularies cannot encode Malayalam script, so feeding such
    cues would only inject <unk> tokens. Multilingual models (e.g. mT5) keep them.
    """
    if not cues:
        return []
    if tokenizer is None:
        return list(cues)[:max_cues]
    unk_id = getattr(tokenizer, "unk_token_id", None)
    kept = []
    for cue in cues:
        cue = str(cue).strip()
        if not cue:
            continue
        ids = tokenizer(cue, add_special_tokens=False)["input_ids"]
        if ids and (unk_id is None or unk_id not in ids):
            kept.append(cue)
        if len(kept) >= max_cues:
            break
    return kept


def build_explainer_pairs(
    df: pd.DataFrame,
    tokenizer: Any = None,
    cues_by_image: Optional[Dict[str, List[str]]] = None,
) -> List[tuple]:
    """Builds (prompt, human explanation) pairs, optionally grounded with attribution cue words."""
    pairs = []
    for _, row in df.iterrows():
        expl = str(row.get("Explanation", "")).strip()
        if not expl or expl.lower() == "nan":
            continue
        txt = str(row.get("Meme_Text_Original", "")).strip()
        trans = str(row.get("English Translation of Meme_Text", "")).strip()
        if trans.lower() == "nan":
            trans = ""
        img_name = str(row.get("Image_Filename", "")).strip()
        cues = (cues_by_image or {}).get(img_name, [])
        prompt = format_explainer_prompt(
            text=txt,
            translation=trans,
            humour=str(row.get("Humour", "No")),
            sarcasm=str(row.get("Sarcasm", "No")),
            irony=str(row.get("Irony", "No")),
            offensive=str(row.get("Offensive", "No")),
            emotion=str(row.get("Emotion (Happy/Sad/Angry/Fear/Surprise/Neutral)", "Neutral")),
            top_tokens=filter_representable_cues(tokenizer, cues),
        )
        pairs.append((prompt, expl))
    return pairs


class _ExplainerDataset(Dataset):
    def __init__(self, pairs: List[tuple], tokenizer: Any, max_src: int = 160, max_tgt: int = 64):
        self.pairs = pairs
        self.tokenizer = tokenizer
        self.max_src = max_src
        self.max_tgt = max_tgt

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        src, tgt = self.pairs[idx]
        enc = self.tokenizer(src, max_length=self.max_src, truncation=True)
        dec = self.tokenizer(text_target=tgt, max_length=self.max_tgt, truncation=True)
        return {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "labels": dec["input_ids"],
        }


def _make_explainer_collate(tokenizer: Any):
    """Pads each batch to its own longest sequence (faster than fixed max_length padding)."""
    def collate(batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        src = tokenizer.pad(
            [{"input_ids": b["input_ids"], "attention_mask": b["attention_mask"]} for b in batch],
            return_tensors="pt",
        )
        max_len = max(len(b["labels"]) for b in batch)
        labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
        for i, b in enumerate(batch):
            labels[i, : len(b["labels"])] = torch.tensor(b["labels"], dtype=torch.long)
        return {"input_ids": src["input_ids"], "attention_mask": src["attention_mask"], "labels": labels}
    return collate


def train_explanation_generator(
    train_df: pd.DataFrame,
    output_dir: Path,
    device: torch.device,
    base_model_name: str = "google/flan-t5-base",
    epochs: int = 15,
    batch_size: int = 16,
    lr: float = 3e-4,
    cues_by_image: Optional[Dict[str, List[str]]] = None,
    val_fraction: float = 0.1,
    patience: int = 3,
    seed: int = 42,
    resume: bool = False,
) -> Optional[Path]:
    """
    Fine-tunes a seq2seq model (default flan-t5-base) on human meme explanations.

    - Prompts include attribution cue words (cues_by_image) so the generator is
      trained on the same grounded input it receives at evaluation time.
    - Holds out val_fraction of pairs; keeps the checkpoint with the lowest
      validation loss and stops after `patience` epochs without improvement.
    - resume=True: base_model_name points at a previously saved explainer; its
      current validation loss becomes the bar to beat, so a worse epoch never
      overwrites it.
    """
    if not SEQ2SEQ_AVAILABLE:
        return None

    try:
        from transformers import get_linear_schedule_with_warmup
    except ImportError:
        get_linear_schedule_with_warmup = None

    tokenizer = T5Tokenizer.from_pretrained(base_model_name)
    pairs = build_explainer_pairs(train_df, tokenizer=tokenizer, cues_by_image=cues_by_image)
    if len(pairs) < 20:
        return None

    if cues_by_image:
        total_cues = sum(len(v[:3]) for v in cues_by_image.values())
        kept_cues = sum(len(filter_representable_cues(tokenizer, v)) for v in cues_by_image.values())
        pct = 100.0 * kept_cues / max(total_cues, 1)
        print(f"[XAI] Cue words representable by {base_model_name} tokenizer: {kept_cues}/{total_cues} ({pct:.1f}%)")
        if pct < 50:
            print("[XAI] Most cue words are dropped (likely Malayalam script). "
                  "Consider --explainer_model google/mt5-small --lr 5e-4 for Malayalam-aware cues.")

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(pairs))
    n_val = max(1, int(len(pairs) * val_fraction))
    val_pairs = [pairs[i] for i in order[:n_val]]
    trn_pairs = [pairs[i] for i in order[n_val:]]

    print(f"[XAI] Fine-tuning {base_model_name} on {len(trn_pairs)} explanations "
          f"(val {len(val_pairs)}, up to {epochs} epochs, patience {patience}) on {device}...")
    model = AutoModelForSeq2SeqLM.from_pretrained(base_model_name).to(device)

    collate = _make_explainer_collate(tokenizer)
    trn_loader = DataLoader(_ExplainerDataset(trn_pairs, tokenizer), batch_size=batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(_ExplainerDataset(val_pairs, tokenizer), batch_size=batch_size, shuffle=False, collate_fn=collate)

    # Adafactor (the optimizer T5 was trained with) keeps factored second moments,
    # so flan-t5-base fits in ~4 GB of GPU memory where AdamW would not.
    try:
        from transformers.optimization import Adafactor
        optimizer = Adafactor(
            model.parameters(), lr=lr, scale_parameter=False, relative_step=False,
            warmup_init=False, weight_decay=0.01,
        )
    except ImportError:
        optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = None
    if get_linear_schedule_with_warmup is not None:
        total_steps = max(1, len(trn_loader) * epochs)
        scheduler = get_linear_schedule_with_warmup(optimizer, int(0.06 * total_steps), total_steps)

    def _val_loss() -> float:
        model.eval()
        total = 0.0
        with torch.no_grad():
            for batch in val_loader:
                total += model(**{k: v.to(device) for k, v in batch.items()}).loss.item()
        return total / max(len(val_loader), 1)

    output_dir.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    if resume:
        best_val = _val_loss()
        print(f"  [Explainer] Resuming from {base_model_name} | starting Val Loss: {best_val:.4f}")
    bad_epochs = 0
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in trn_loader:
            optimizer.zero_grad()
            out = model(**{k: v.to(device) for k, v in batch.items()})
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            total_loss += out.loss.item()

        val_loss = _val_loss()
        trn_loss = total_loss / max(len(trn_loader), 1)

        improved = val_loss < best_val - 1e-4
        print(f"  [Explainer] Epoch {epoch}/{epochs} | Train Loss: {trn_loss:.4f} | Val Loss: {val_loss:.4f}"
              f"{' *' if improved else ''}")
        if improved:
            best_val = val_loss
            bad_epochs = 0
            model.save_pretrained(output_dir)
            tokenizer.save_pretrained(output_dir)
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"  [Explainer] Early stopping (no val improvement for {patience} epochs).")
                break

    print(f"[XAI] Saved best explanation generator (val loss {best_val:.4f}) to {output_dir}")
    return output_dir


class MultimodalExplainabilityEngine:
    """
    Explainability and reasoning engine that coordinates Grad-CAM, LIME, SHAP,
    evaluates attribution faithfulness (text deletion & visual saliency masking),
    and synthesizes grounded natural language explanations.
    """

    def __init__(
        self,
        model: Optional[torch.nn.Module] = None,
        tokenizer: Optional[Any] = None,
        device: Optional[torch.device] = None,
        config: Optional[Any] = None,
        explainer_dir: Optional[Path] = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device or torch.device("cpu")
        self.config = config

        self.explainer_model = None
        self.explainer_tokenizer = None
        self.num_beams = int(getattr(config, "explainer_num_beams", 4)) if config is not None else 4
        self._gradcam = None
        ckpt_dir = explainer_dir or (
            Path(config.checkpoints_dir) / "explainer_t5" if config is not None else None
        )
        if SEQ2SEQ_AVAILABLE and ckpt_dir is not None and ckpt_dir.exists():
            try:
                self.explainer_tokenizer = T5Tokenizer.from_pretrained(str(ckpt_dir))
                self.explainer_model = AutoModelForSeq2SeqLM.from_pretrained(str(ckpt_dir)).to(self.device)
                self.explainer_model.eval()
            except Exception as e:
                print(f"[XAI] Could not load T5 explainer from {ckpt_dir}: {e}")

    def compute_semantic_similarity(self, reference: str, hypothesis: str) -> float:
        """Computes cosine similarity using the model's MuRIL text encoder."""
        if self.model is None or self.tokenizer is None or not reference.strip() or not hypothesis.strip():
            return 0.0
        if not hasattr(self.model, "text_encoder"):
            return 0.0

        self.model.eval()
        with torch.no_grad():
            enc_ref = self.tokenizer(reference, padding=True, truncation=True, max_length=64, return_tensors="pt").to(self.device)
            enc_hyp = self.tokenizer(hypothesis, padding=True, truncation=True, max_length=64, return_tensors="pt").to(self.device)
            emb_ref = self.model.text_encoder(enc_ref["input_ids"], attention_mask=enc_ref["attention_mask"])
            emb_hyp = self.model.text_encoder(enc_hyp["input_ids"], attention_mask=enc_hyp["attention_mask"])
            sim = F.cosine_similarity(emb_ref, emb_hyp, dim=-1).item()
        return round(float(max(0.0, sim)), 4)

    def synthesize_explanation(
        self,
        predictions: Dict[str, Dict[str, Any]],
        text: str,
        translation: str = "",
        top_tokens: Optional[List[str]] = None,
        ground_truth_explanation: str = "",
    ) -> Dict[str, Any]:
        """Synthesizes natural-language reasoning using fine-tuned T5 (or template fallback)."""
        humour = predictions.get("humour", {}).get("label", "No")
        sarcasm = predictions.get("sarcasm", {}).get("label", "No")
        offensive = predictions.get("offensive", {}).get("label", "No")
        irony = predictions.get("motivational", {}).get("label", "No")
        emotion = predictions.get("overall_sentiment", {}).get("label", "Neutral")

        explanation_text = ""
        if self.explainer_model is not None and self.explainer_tokenizer is not None:
            prompt = format_explainer_prompt(
                text=text,
                translation=translation,
                humour=humour,
                sarcasm=sarcasm,
                irony=irony,
                offensive=offensive,
                emotion=emotion,
                top_tokens=filter_representable_cues(self.explainer_tokenizer, top_tokens),
            )
            with torch.no_grad():
                enc = self.explainer_tokenizer(
                    prompt, max_length=160, truncation=True, return_tensors="pt"
                ).to(self.device)
                gen_ids = self.explainer_model.generate(
                    **enc,
                    max_new_tokens=64,
                    num_beams=self.num_beams,
                    no_repeat_ngram_size=3,
                    early_stopping=True,
                )
                explanation_text = self.explainer_tokenizer.decode(gen_ids[0], skip_special_tokens=True).strip()

        if not explanation_text:
            keywords_str = ", ".join(f"'{k}'" for k in (top_tokens or [])[:4])
            reasoning_parts = []
            if humour.lower() == "yes":
                reasoning_parts.append("employs comedic timing and caricature")
            if sarcasm.lower() == "yes":
                reasoning_parts.append("exhibits sarcastic contrast between statement and reality")
            if irony.lower() == "yes":
                reasoning_parts.append("presents an ironic inversion of expectations")
            if offensive.lower() == "yes":
                reasoning_parts.append("contains potentially sensitive or offensive tropes")
            if not reasoning_parts:
                reasoning_parts.append("presents a straightforward cultural commentary")
            context_text = translation if translation else text
            if len(context_text) > 80:
                context_text = context_text[:77] + "..."
            explanation_text = (
                f"This meme depicts a situation evoking a predominant '{emotion}' emotion. "
                f"The narrative ({context_text}) {'; '.join(reasoning_parts)}."
            )
            if keywords_str:
                explanation_text += f" Salient text cues driving the classification include {keywords_str}."

        metrics = {}
        if ground_truth_explanation:
            metrics["bleu_1"] = round(calculate_bleu(ground_truth_explanation, explanation_text), 4)
            metrics.update(calculate_rouge(ground_truth_explanation, explanation_text))
            metrics["semantic_similarity"] = self.compute_semantic_similarity(
                ground_truth_explanation, explanation_text
            )

        return {
            "synthesized_explanation": explanation_text,
            "predictions_summary": {
                "humour": humour,
                "sarcasm": sarcasm,
                "irony": irony,
                "offensive": offensive,
                "emotion": emotion,
            },
            "top_tokens": top_tokens or [],
            "ground_truth_explanation": ground_truth_explanation,
            "metrics": metrics,
        }

    # ------------------------------------------------------------------
    # Gradient-based token / word saliency (uses the model's real forward path)
    # ------------------------------------------------------------------
    def _logits_from_embeds(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        image_features: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Runs MuRIL from word embeddings (HF adds position/type embeddings + LayerNorm),
        then pooling, projection, fusion and all 5 heads, exactly like the model's forward.
        """
        te = self.model.text_encoder
        hidden = te.transformer(inputs_embeds=inputs_embeds, attention_mask=attention_mask).last_hidden_state
        if getattr(te, "pooling", "cls") == "cls":
            pooled = hidden[:, 0, :]
        else:
            m = attention_mask.unsqueeze(-1).float()
            pooled = (hidden * m).sum(1) / m.sum(1).clamp(min=1e-9)
        text_feat = te.projection(pooled)
        if image_features.shape[0] != text_feat.shape[0]:
            image_features = image_features.expand(text_feat.shape[0], -1)
        fused = self.model.fusion(text_feat, image_features)
        return {key: getattr(self.model, head)(fused) for key, head in TASK_HEADS.items()}

    def token_saliency(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        image_features: torch.Tensor,
        task: Optional[str] = None,
    ) -> torch.Tensor:
        """
        Gradient x input saliency per token position, shape (L,).
        task=None explains the joint prediction (sum of predicted-class log-probs over all 5 heads).
        """
        self.model.eval()
        word_emb = self.model.text_encoder.transformer.embeddings.word_embeddings
        inputs_embeds = word_emb(input_ids).detach().requires_grad_(True)
        logits = self._logits_from_embeds(inputs_embeds, attention_mask, image_features.detach())
        tasks = [task] if task else list(TASK_HEADS.keys())
        objective = 0.0
        for t in tasks:
            logp = F.log_softmax(logits[_task_key(t)], dim=-1)
            objective = objective + logp[0, int(logp[0].argmax().item())]
        self.model.zero_grad(set_to_none=True)
        objective.backward()
        return (inputs_embeds.grad * inputs_embeds).sum(-1).abs()[0].detach()

    def word_saliency(
        self,
        text: str,
        image_tensor: torch.Tensor,
        task: Optional[str] = None,
        max_length: int = 64,
    ) -> List[tuple]:
        """Ranks whitespace words of `text` by summed gradient x input saliency of their sub-tokens."""
        words = text.split()
        if not words or self.model is None or self.tokenizer is None:
            return []
        enc = self.tokenizer(
            words, is_split_into_words=True, truncation=True, max_length=max_length, return_tensors="pt"
        )
        input_ids = enc["input_ids"].to(self.device)
        attention_mask = enc["attention_mask"].to(self.device)
        with torch.no_grad():
            img_feat = self.model.image_encoder(image_tensor.to(self.device))
        sal = self.token_saliency(input_ids, attention_mask, img_feat, task=task).cpu().numpy()
        scores: Dict[int, float] = {}
        for pos, w_id in enumerate(enc.word_ids(0)):
            if w_id is not None:
                scores[w_id] = scores.get(w_id, 0.0) + float(sal[pos])
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        return [(words[w], s) for w, s in ranked]

    def cue_words(self, text: str, image_tensor: torch.Tensor, k: int = 3, max_length: int = 64) -> List[str]:
        """Top-k distinct words driving the joint 5-task prediction (used as T5 cues)."""
        seen, cues = set(), []
        for w, _ in self.word_saliency(text, image_tensor, task=None, max_length=max_length):
            key = w.lower().strip(".,!?\"'()[]")
            if len(key) < 2 or key in seen:
                continue
            seen.add(key)
            cues.append(w)
            if len(cues) >= k:
                break
        return cues

    # ------------------------------------------------------------------
    # Faithfulness (deletion tests with random baselines)
    # ------------------------------------------------------------------
    def evaluate_token_faithfulness(
        self,
        images: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        task: str = "offensive",
        top_k: int = 5,
        n_random: int = 3,
        seed: int = 0,
    ) -> Dict[str, float]:
        """
        AOPC-style deletion test. Replaces the top-k salient tokens (cumulatively,
        k = 1..top_k) with [MASK] and averages the signed drop in the predicted
        class probability. The same is done for randomly chosen tokens.

        Returns {"attributed": drop, "random": drop, "gain": attributed - random}.
        A faithful attribution has gain > 0.
        """
        empty = {"attributed": 0.0, "random": 0.0, "gain": 0.0}
        if self.model is None or not hasattr(self.model, "text_encoder"):
            return empty
        self.model.eval()
        key = _task_key(task)

        with torch.no_grad():
            img_feat = self.model.image_encoder(images)
            orig = self.model(input_ids=input_ids, attention_mask=attention_mask, image_features=img_feat)
            probs = F.softmax(orig[key], dim=-1)[0]
            pred = int(probs.argmax().item())
            orig_conf = float(probs[pred].item())

        sal = self.token_saliency(input_ids, attention_mask, img_feat, task=task)

        special = set(getattr(self.tokenizer, "all_special_ids", []) or [0, 100, 101, 102, 103, 104, 105])
        valid = [
            i for i in range(input_ids.size(1))
            if attention_mask[0, i].item() > 0 and int(input_ids[0, i].item()) not in special
        ]
        if not valid:
            return empty
        k_max = min(top_k, len(valid))
        mask_id = getattr(self.tokenizer, "mask_token_id", None)
        if mask_id is None:
            mask_id = getattr(self.tokenizer, "pad_token_id", 0) or 0

        ranked = sorted(valid, key=lambda i: float(sal[i].item()), reverse=True)
        rng = np.random.default_rng(seed)
        orderings = [ranked] + [list(rng.permutation(valid)) for _ in range(n_random)]

        # Build every cumulative deletion as one batch: (1 + n_random) * k_max rows
        variants = []
        for order in orderings:
            ids = input_ids[0].clone()
            for pos in order[:k_max]:
                ids[pos] = mask_id
                variants.append(ids.clone())
        batch_ids = torch.stack(variants)
        batch_mask = attention_mask.expand(batch_ids.size(0), -1)
        with torch.no_grad():
            out = self.model(input_ids=batch_ids, attention_mask=batch_mask, image_features=img_feat)
            confs = F.softmax(out[key], dim=-1)[:, pred].cpu().numpy()
        drops = (orig_conf - confs).reshape(len(orderings), k_max).mean(axis=1)

        attributed = float(drops[0])
        random_drop = float(drops[1:].mean()) if n_random > 0 else 0.0
        return {"attributed": attributed, "random": random_drop, "gain": attributed - random_drop}

    def evaluate_visual_faithfulness(
        self,
        images: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        task: str = "sarcasm",
        mask_ratio: float = 0.25,
        n_random: int = 3,
        seed: int = 0,
    ) -> Dict[str, float]:
        """
        Masks the top `mask_ratio` ViT patches ranked by the same Grad-CAM map the app
        displays (set to 0 = dataset mean after normalisation) and measures the drop in
        predicted-class probability, versus masking the same number of random patches.

        Returns {"attributed": drop, "random": drop, "gain": attributed - random}.
        """
        empty = {"attributed": 0.0, "random": 0.0, "gain": 0.0}
        if self.model is None:
            return empty
        self.model.eval()
        key = _task_key(task)

        with torch.no_grad():
            orig = self.model(images=images, input_ids=input_ids, attention_mask=attention_mask)
            probs = F.softmax(orig[key], dim=-1)[0]
            pred = int(probs.argmax().item())
            orig_conf = float(probs[pred].item())
            text_feat = self.model.text_encoder(input_ids, attention_mask=attention_mask)

        if self._gradcam is None:
            from explainability.gradcam import VisionGradCAM
            self._gradcam = VisionGradCAM(self.model, device=self.device)
        cam = self._gradcam.generate_cam(
            images.clone().detach(), input_ids, attention_mask, task=task, target_class_idx=pred
        )
        self.model.zero_grad(set_to_none=True)

        cam = np.asarray(cam, dtype=np.float32)
        side = cam.shape[0]
        n_patches = side * side
        n_mask = max(1, int(round(mask_ratio * n_patches)))
        H, W = images.shape[-2:]
        ph, pw = H // side, W // side

        rng = np.random.default_rng(seed)
        patch_sets = [np.argsort(-cam.flatten())[:n_mask]] + [
            rng.choice(n_patches, size=n_mask, replace=False) for _ in range(n_random)
        ]
        variants = []
        for patches in patch_sets:
            img = images[0].clone()
            for p in patches:
                r, c = divmod(int(p), side)
                img[:, r * ph:(r + 1) * ph, c * pw:(c + 1) * pw] = 0.0
            variants.append(img)
        batch = torch.stack(variants).to(self.device)

        with torch.no_grad():
            img_feat = self.model.image_encoder(batch)
            fused = self.model.fusion(text_feat.expand(batch.size(0), -1), img_feat)
            logits = getattr(self.model, TASK_HEADS[key])(fused)
            confs = F.softmax(logits, dim=-1)[:, pred].cpu().numpy()
        drops = orig_conf - confs

        attributed = float(drops[0])
        random_drop = float(drops[1:].mean()) if n_random > 0 else 0.0
        return {"attributed": attributed, "random": random_drop, "gain": attributed - random_drop}

    def evaluate_faithfulness(
        self,
        images: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        top_token_indices: Optional[List[int]] = None,
        task: str = "offensive",
    ) -> float:
        """Backward-compatible wrapper: returns the attributed token-deletion drop."""
        if not top_token_indices:
            return self.evaluate_token_faithfulness(images, input_ids, attention_mask, task=task)["attributed"]
        if self.model is None:
            return 0.0
        self.model.eval()
        key = _task_key(task)
        mask_id = getattr(self.tokenizer, "mask_token_id", None) or 0
        with torch.no_grad():
            orig_probs = F.softmax(self.model(images, input_ids, attention_mask=attention_mask)[key], dim=-1)
            pred = int(orig_probs[0].argmax().item())
            masked_ids = input_ids.clone()
            for idx in top_token_indices:
                if idx < masked_ids.size(1):
                    masked_ids[0, idx] = mask_id
            masked_probs = F.softmax(self.model(images, masked_ids, attention_mask=attention_mask)[key], dim=-1)
            return float(orig_probs[0, pred].item() - masked_probs[0, pred].item())
