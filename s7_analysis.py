"""
S7 explainability and error analysis (paper sections 7 and Limitations).

Uses the trained fusion model in checkpoints/best_model.pth and this project's
own seeded split (450 test memes). Swap in S3's frozen split files when they exist.

Produces results/s7/:
  word_attributions_all.csv        Integrated Gradients word weights for every meme, toward every emotion
  top_words_per_emotion.csv/.png   Top-10 words per emotion (all memes, and per language)
  language_comparison.csv/.png     Malayalam vs Manglish vs English: scores, text reliance, fragmentation
  modality_shapley_test.csv        Exact 2-player Shapley split of each prediction into image vs text
  image_explanations/*.png         Image LIME, image SHAP and Grad-CAM over superpixels
  image_region_faithfulness.json   Deletion test: LIME vs SHAP vs Grad-CAM vs random regions
  error_analysis.xlsx              Misclassified test memes with automatic categories + a column to hand-tag
  S7_REPORT.md, s7_summary.json    Tables and numbers for the paper draft

Examples:
  python s7_analysis.py
  python s7_analysis.py --skip_images                 # words, languages and errors only
  python s7_analysis.py --n_faith 50 --ig_steps 32
"""

import sys
import re
import json
import argparse
import unicodedata
from collections import defaultdict
from pathlib import Path

_project_root = Path(__file__).resolve().parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix
from transformers import AutoTokenizer

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from utils.config import default_config
from utils.seed import set_seed, get_device
from preprocessing.dataset import MalayalamMemeDataset
from explainability.gradcam import VisionGradCAM
from train_explainer import load_classifier

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
HEADS = {
    "humour": "humour_head",
    "sarcasm": "sarcasm_head",
    "offensive": "offensive_head",
    "motivational": "motivational_head",
    "overall_sentiment": "sentiment_head",
}
TASK_NAMES = {
    "humour": "Humour", "sarcasm": "Sarcasm", "offensive": "Offensive",
    "motivational": "Irony", "overall_sentiment": "Emotion",
}
LABEL_KEYS = {
    "humour": "humour_label", "sarcasm": "sarcasm_label", "offensive": "offensive_label",
    "motivational": "motivational_label", "overall_sentiment": "sentiment_label",
}
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406])
IMAGENET_STD = np.array([0.229, 0.224, 0.225])

# Chart tokens (same blue/red as the Streamlit app; validated default slots)
BLUE, ORANGE, RED = "#257de0", "#f47230", "#ec4647"
INK, INK_2, GRID, MID = "#191919", "#5f6368", "#eef0f3", "#efefef"
DIVERGING = LinearSegmentedColormap.from_list("s7_div", [RED, MID, BLUE])

MANUAL_CATEGORIES = [
    "Sarcasm / irony", "Cultural or film reference", "Label ambiguity",
    "Image-text mismatch", "Needs world knowledge", "Text unreadable / missing",
    "Model bias (majority class)", "Other",
]

plt.rcParams.update({
    "font.family": ["Nirmala UI", "Segoe UI", "DejaVu Sans"],
    "axes.edgecolor": GRID, "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 12,
    "axes.titleweight": "bold", "axes.titlecolor": INK, "figure.dpi": 110,
})


def norm_word(w: str) -> str:
    """Lower-case and strip punctuation, keeping Malayalam vowel signs (Unicode marks)."""
    w = unicodedata.normalize("NFC", w.lower())
    w = "".join(ch for ch in w if unicodedata.category(ch)[0] in "LMN")
    return w


def macro_f1(y, p):
    y, p = np.asarray(y), np.asarray(p)
    keep = y != -100
    if keep.sum() == 0:
        return float("nan")
    return float(f1_score(y[keep], p[keep], average="macro", zero_division=0))


def accuracy(y, p):
    y, p = np.asarray(y), np.asarray(p)
    keep = y != -100
    return float(accuracy_score(y[keep], p[keep])) if keep.sum() else float("nan")


# ---------------------------------------------------------------------------
# Model helpers
# ---------------------------------------------------------------------------
class Analyzer:
    def __init__(self, model, tokenizer, device, config):
        self.model, self.tok, self.device, self.config = model, tokenizer, device, config
        self.labels = {
            "humour": config.humour_labels, "sarcasm": config.sarcasm_labels,
            "offensive": config.offensive_labels, "motivational": config.motivational_labels,
            "overall_sentiment": config.sentiment_labels,
        }
        self.emotions = list(config.sentiment_labels)
        with torch.no_grad():
            # Baselines: mean-colour image (zeros after ImageNet normalisation) and empty text
            self.img0 = model.image_encoder(torch.zeros(1, 3, 224, 224, device=device))
            enc = tokenizer([""], return_tensors="pt").to(device)
            self.txt0 = model.text_encoder(enc["input_ids"], attention_mask=enc["attention_mask"])

    @torch.no_grad()
    def heads(self, text_feat, img_feat):
        n = max(text_feat.shape[0], img_feat.shape[0])
        text_feat, img_feat = text_feat.expand(n, -1), img_feat.expand(n, -1)
        fused = self.model.fusion(text_feat, img_feat)
        return {t: F.softmax(getattr(self.model, h)(fused), -1) for t, h in HEADS.items()}

    def encode_text(self, texts, max_length=None):
        texts = [t if t else "" for t in texts]
        return self.tok(texts, padding=True, truncation=True,
                        max_length=max_length or self.config.max_seq_length, return_tensors="pt").to(self.device)

    # ---- Integrated Gradients over whole words, toward every emotion class ----
    def ig_words(self, text, img_feat, steps=64, true_class=-100):
        words = text.split()
        if not words:
            return words, np.zeros((len(self.emotions), 0)), 0.0, 0
        enc = self.tok(words, is_split_into_words=True, truncation=True,
                       max_length=self.config.max_seq_length, return_tensors="pt")
        ids = enc["input_ids"].to(self.device)
        att = enc["attention_mask"].to(self.device)
        word_ids = enc.word_ids(0)
        te = self.model.text_encoder
        emb_layer = te.transformer.embeddings.word_embeddings
        base_ids = ids.clone()
        for pos, w in enumerate(word_ids):
            if w is not None:
                base_ids[0, pos] = self.tok.pad_token_id
        with torch.no_grad():
            x = emb_layer(ids)
            x0 = emb_layer(base_ids)
        def logp_of(e):
            h = te.transformer(inputs_embeds=e, attention_mask=att).last_hidden_state
            p = h[:, 0, :] if getattr(te, "pooling", "cls") == "cls" else h.mean(1)
            return F.log_softmax(self.model.sentiment_head(self.model.fusion(te.projection(p), img_feat)), -1)[0]
        with torch.no_grad():
            lp, lp0 = logp_of(x), logp_of(x0)
        c_pred = int(lp.argmax())
        # Only the predicted and the annotated emotion (64-step IG toward all 6 is ~3x slower)
        classes = sorted({c_pred} | ({int(true_class)} if true_class >= 0 else set()))
        C_all, Cn, L = len(self.emotions), len(classes), ids.shape[1]
        alphas = (torch.arange(steps, device=self.device, dtype=x.dtype) + 0.5) / steps
        targets_all = torch.tensor(classes, device=self.device).repeat_interleave(steps)
        alphas_all = alphas.repeat(Cn)
        rows_per_chunk = int(min(192, max(16, 4096 // L)))
        row_grads = []
        for r0 in range(0, Cn * steps, rows_per_chunk):
            a = alphas_all[r0:r0 + rows_per_chunk]
            tgt = targets_all[r0:r0 + rows_per_chunk]
            path = (x0 + a.view(-1, 1, 1) * (x - x0)).detach().requires_grad_(True)
            hidden = te.transformer(inputs_embeds=path, attention_mask=att.expand(len(a), -1)).last_hidden_state
            pooled = hidden[:, 0, :] if getattr(te, "pooling", "cls") == "cls" else hidden.mean(1)
            fused = self.model.fusion(te.projection(pooled), img_feat.expand(len(a), -1))
            logp = F.log_softmax(self.model.sentiment_head(fused), -1)
            obj = logp[torch.arange(len(a), device=self.device), tgt].sum()
            row_grads.append(torch.autograd.grad(obj, path)[0])
        grads = torch.cat(row_grads).view(Cn, steps, L, -1).mean(1)
        part = (grads * (x - x0)).sum(-1).detach().cpu().numpy()  # (Cn, L)
        tok_attr = np.full((C_all, L), np.nan)
        tok_attr[classes] = part

        # Completeness check for the predicted class: sum(attr) should equal logp(x) - logp(x0)
        delta = float(lp[c_pred] - lp0[c_pred])
        err = abs(np.nansum(tok_attr[c_pred]) - delta) / (abs(delta) + 1e-6)

        C = C_all
        word_attr = np.zeros((C, len(words)))
        for pos, w in enumerate(word_ids):
            if w is not None:
                word_attr[:, w] += tok_attr[:, pos]
        n_tok = sum(1 for w in word_ids if w is not None)
        return words, word_attr, float(err), n_tok


# ---------------------------------------------------------------------------
# Step 1: features, predictions and exact modality Shapley for every meme
# ---------------------------------------------------------------------------
def run_predictions(an, ds, batch_size=32):
    rows, img_feats = [], []
    for start in tqdm(range(0, len(ds), batch_size), desc="Predictions"):
        idx = list(range(start, min(len(ds), start + batch_size)))
        imgs = torch.stack([ds[i]["image"] for i in idx]).to(an.device)
        texts = [ds.samples[i]["primary_text"] for i in idx]
        enc = an.encode_text(texts)
        with torch.no_grad():
            I = an.model.image_encoder(imgs)
            T = an.model.text_encoder(enc["input_ids"], attention_mask=enc["attention_mask"])
        full = an.heads(T, I)
        no_text = an.heads(an.txt0.expand(len(idx), -1), I)
        no_img = an.heads(T, an.img0.expand(len(idx), -1))
        none = an.heads(an.txt0, an.img0)
        img_feats.append(I.cpu())
        for j, i in enumerate(idx):
            s = ds.samples[i]
            r = {"image_name": s["image_name"], "language": s["language"], "text": s["primary_text"],
                 "translation": s["translation"]}
            for t in HEADS:
                p = full[t][j]
                pred = int(p.argmax())
                r[f"{t}_true"] = int(s[LABEL_KEYS[t]])
                r[f"{t}_pred"] = pred
                r[f"{t}_conf"] = float(p[pred])
                # Exact Shapley values of the two "players" (text, image) for the predicted class
                v_ti, v_i = float(p[pred]), float(no_text[t][j][pred])
                v_t, v_0 = float(no_img[t][j][pred]), float(none[t][0][pred])
                phi_t = 0.5 * ((v_ti - v_i) + (v_t - v_0))
                phi_i = 0.5 * ((v_ti - v_t) + (v_i - v_0))
                r[f"{t}_phi_text"], r[f"{t}_phi_image"] = phi_t, phi_i
                r[f"{t}_text_share"] = abs(phi_t) / (abs(phi_t) + abs(phi_i) + 1e-9)
                if t == "overall_sentiment":
                    for k, lab in enumerate(an.emotions):
                        r[f"p_{lab}"] = float(p[k])
            rows.append(r)
    return pd.DataFrame(rows), torch.cat(img_feats)


# ---------------------------------------------------------------------------
# Step 2: Integrated Gradients word attributions for every meme
# ---------------------------------------------------------------------------
def run_word_attributions(an, ds, img_feats, steps):
    word_rows, meme_rows = [], []
    for i in tqdm(range(len(ds)), desc="Integrated Gradients"):
        s = ds.samples[i]
        out = an.ig_words(s["primary_text"], img_feats[i:i + 1].to(an.device), steps=steps,
                          true_class=s["sentiment_label"])
        words, attr = out[0], out[1]
        if not words:
            meme_rows.append({"image_name": s["image_name"], "ig_completeness_err": np.nan,
                              "n_words": 0, "n_subword_tokens": 0})
            continue
        err, n_tok = out[2], out[3]
        meme_rows.append({"image_name": s["image_name"], "ig_completeness_err": err,
                          "n_words": len(words), "n_subword_tokens": n_tok})
        for w_i, w in enumerate(words):
            row = {"image_name": s["image_name"], "language": s["language"],
                   "true_emotion": an.emotions[s["sentiment_label"]] if s["sentiment_label"] >= 0 else "",
                   "position": w_i,
                   "word": w, "word_norm": norm_word(w)}
            for c, lab in enumerate(an.emotions):
                row[f"attr_{lab}"] = float(attr[c, w_i])
            word_rows.append(row)
    return pd.DataFrame(word_rows), pd.DataFrame(meme_rows)


def top_words(words_df, emotions, k=10, min_count=5):
    """For each emotion: words with the highest mean IG attribution toward it, over memes labelled with it."""
    df = words_df[words_df["word_norm"].str.len() >= 2]
    df = df[~df["word_norm"].str.isdigit()]
    out = []
    for e in emotions:
        d = df[df["true_emotion"] == e]
        if d.empty:
            continue
        # Count a word once per meme so a repeated word in one meme doesn't dominate
        per_meme = d.groupby(["word_norm", "image_name"])[f"attr_{e}"].sum().reset_index()
        agg = per_meme.groupby("word_norm").agg(n_memes=("image_name", "nunique"), mean=(f"attr_{e}", "mean"))
        top = agg[agg["n_memes"] >= min_count].sort_values("mean", ascending=False).head(k)
        for rank, (w, r) in enumerate(top.iterrows(), 1):
            out.append({"emotion": e, "rank": rank, "word": w, "mean_attribution": round(r["mean"], 4),
                        "n_memes": int(r["n_memes"]), "english_gloss": ""})
    return pd.DataFrame(out)


def plot_top_words(tw, emotions, path, title):
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    for ax, e in zip(axes.flat, emotions):
        d = tw[tw["emotion"] == e].sort_values("mean_attribution")
        if d.empty:
            ax.set_visible(False)
            continue
        ax.barh(d["word"], d["mean_attribution"], color=BLUE, height=0.6)
        ax.set_title(e, loc="left")
        ax.grid(axis="x", color=GRID)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", labelsize=11, length=0)
        ax.tick_params(axis="x", labelsize=9)
        for y, (v, n) in enumerate(zip(d["mean_attribution"], d["n_memes"])):
            ax.text(v, y, f"  n={n}", va="center", fontsize=8, color=INK_2)
        ax.set_xlim(0, d["mean_attribution"].max() * 1.3)
    fig.suptitle(title, x=0.01, ha="left", fontsize=14, fontweight="bold", color=INK)
    fig.text(0.01, 0.005, "Mean Integrated Gradients attribution toward the emotion's log-probability, over memes "
             "labelled with that emotion (fusion model, text branch). n = such memes containing the word.",
             fontsize=9, color=INK_2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    fig.savefig(path, dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Step 3: language comparison
# ---------------------------------------------------------------------------
def language_comparison(test_pred, meme_attr, words_df, emotions):
    df = test_pred.merge(meme_attr, on="image_name", how="left")
    rows = []
    for lang in ["Malayalam", "Manglish", "English"]:
        d = df[df["language"] == lang]
        if d.empty:
            continue
        r = {"language": lang, "n_test_memes": len(d)}
        for t in HEADS:
            r[f"{TASK_NAMES[t]}_macro_f1"] = round(macro_f1(d[f"{t}_true"], d[f"{t}_pred"]), 4)
            r[f"{TASK_NAMES[t]}_accuracy"] = round(accuracy(d[f"{t}_true"], d[f"{t}_pred"]), 4)
        r["emotion_text_share_mean"] = round(d["overall_sentiment_text_share"].mean(), 4)
        r["emotion_pred_happy_rate"] = round((d["overall_sentiment_pred"] == 0).mean(), 4)
        r["mean_words"] = round(d["n_words"].mean(), 2)
        r["subword_tokens_per_word"] = round((d["n_subword_tokens"] / d["n_words"].replace(0, np.nan)).mean(), 3)
        w = words_df[words_df["image_name"].isin(d["image_name"])]
        absmax = w[[f"attr_{e}" for e in emotions]].abs().max(axis=1)
        r["mean_abs_word_attribution"] = round(absmax.mean(), 4) if len(w) else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def plot_language(lc, path):
    d = lc[lc["language"].isin(["Malayalam", "Manglish"])]
    tasks = list(TASK_NAMES.values())
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [3, 1.2]})
    x = np.arange(len(tasks))
    wdt = 0.36
    for k, (lang, col) in enumerate(zip(["Malayalam", "Manglish"], [BLUE, ORANGE])):
        row = d[d["language"] == lang]
        if row.empty:
            continue
        vals = [row[f"{t}_macro_f1"].values[0] for t in tasks]
        n = int(row["n_test_memes"].values[0])
        a1.bar(x + (k - 0.5) * (wdt + 0.02), vals, wdt, color=col, label=f"{lang} (n={n})")
    a1.set_xticks(x, tasks)
    a1.set_ylabel("Macro-F1 (test set)")
    a1.set_ylim(0, 1)
    a1.grid(axis="y", color=GRID)
    a1.set_axisbelow(True)
    a1.legend(frameon=False, loc="upper right")
    a1.set_title("Scores by language", loc="left")
    for k, (lang, col) in enumerate(zip(["Malayalam", "Manglish"], [BLUE, ORANGE])):
        row = d[d["language"] == lang]
        if row.empty:
            continue
        v = row["emotion_text_share_mean"].values[0] * 100
        a2.bar(k, v, 0.6, color=col)
        a2.text(k, v, f"{v:.1f}%", ha="center", va="bottom", fontsize=10, color=INK)
    a2.set_xticks([0, 1], ["Malayalam", "Manglish"])
    a2.set_ylabel("Text share of the emotion prediction (%)")
    a2.set_ylim(0, 100)
    a2.grid(axis="y", color=GRID)
    a2.set_axisbelow(True)
    a2.set_title("How much the text counts", loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Step 4: image LIME / SHAP / Grad-CAM over superpixels
# ---------------------------------------------------------------------------
class ImageRegionExplainer:
    def __init__(self, an, n_segments=50):
        from skimage.segmentation import slic
        self.an, self.slic, self.n_segments = an, slic, n_segments
        self.gradcam = VisionGradCAM(an.model, device=an.device)
        self.fill = (IMAGENET_MEAN * 255).astype(np.uint8)  # same "mean colour" baseline as the modality Shapley

    def load(self, path):
        img = Image.open(path).convert("RGB").resize((224, 224), Image.BICUBIC)
        arr = np.asarray(img)
        segs = self.slic(arr, n_segments=self.n_segments, compactness=10, start_label=0)
        return arr, segs

    def _to_tensor(self, batch_uint8):
        x = torch.from_numpy(batch_uint8).float().div(255).permute(0, 3, 1, 2)
        mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)
        return ((x - mean) / std).to(self.an.device)

    @torch.no_grad()
    def probs(self, batch_uint8, text_feat, bs=32):
        out = []
        for s in range(0, len(batch_uint8), bs):
            I = self.an.model.image_encoder(self._to_tensor(batch_uint8[s:s + bs]))
            out.append(self.an.heads(text_feat, I)["overall_sentiment"].cpu().numpy())
        return np.vstack(out)

    def masked(self, arr, segs, z):
        """z: (n, S) binary keep-mask over superpixels -> (n, H, W, 3) images."""
        imgs = np.repeat(arr[None], len(z), axis=0)
        for k in range(len(z)):
            off = np.isin(segs, np.where(z[k] == 0)[0])
            imgs[k][off] = self.fill
        return imgs

    def lime(self, arr, segs, text_feat, target, n_samples=1000, seed=0):
        from lime import lime_image
        exp = lime_image.LimeImageExplainer(random_state=seed).explain_instance(
            arr, lambda b: self.probs(b.astype(np.uint8), text_feat), labels=(target,),
            hide_color=self.fill, top_labels=None, num_features=segs.max() + 1, num_samples=n_samples,
            segmentation_fn=lambda _: segs, batch_size=64)
        w = np.zeros(segs.max() + 1)
        for seg_id, val in exp.local_exp[target]:
            w[seg_id] = val
        return w

    def shap(self, arr, segs, text_feat, target, n_samples=1000):
        import shap
        S = segs.max() + 1
        f = lambda z: self.probs(self.masked(arr, segs, z), text_feat)[:, target]
        expl = shap.KernelExplainer(f, np.zeros((1, S)))
        vals = expl.shap_values(np.ones((1, S)), nsamples=n_samples, silent=True)
        return np.asarray(vals).reshape(-1)[:S]

    def cam_regions(self, path, text, target, segs):
        tensor = self.an_transform(path)
        enc = self.an.encode_text([text])
        cam = self.gradcam.generate_cam(tensor, enc["input_ids"], enc["attention_mask"],
                                        task="overall_sentiment", target_class_idx=target)
        cam224 = np.asarray(Image.fromarray((cam * 255).astype(np.uint8)).resize((224, 224), Image.BILINEAR)) / 255.0
        return np.array([cam224[segs == s].mean() for s in range(segs.max() + 1)]), cam224

    def an_transform(self, path):
        from preprocessing.image_preprocessing import get_image_transforms
        return get_image_transforms(224, is_training=False)(Image.open(path).convert("RGB")).unsqueeze(0)

    def deletion(self, arr, segs, text_feat, target, scores, k=5):
        p_full = self.probs(arr[None], text_feat)[0, target]
        z = np.ones((1, segs.max() + 1))
        z[0, np.argsort(-scores)[:k]] = 0
        return float(p_full - self.probs(self.masked(arr, segs, z), text_feat)[0, target])


def panel_lime(arr, segs, w, k=5):
    keep = np.isin(segs, np.argsort(-w)[:k][w[np.argsort(-w)[:k]] > 0])
    out = (arr * 0.25 + 255 * 0.75 * 0.85).astype(np.uint8)
    out[keep] = arr[keep]
    from skimage.segmentation import find_boundaries
    out[find_boundaries(keep.astype(int), mode="outer")] = np.array([37, 125, 224])
    return out


def draw_explanations(rows, path, title):
    n = len(rows)
    fig, axes = plt.subplots(n, 4, figsize=(12, 3.05 * n + 0.6))
    axes = np.atleast_2d(axes)
    heads = ["Meme", "LIME: top-5 regions", "SHAP: region weights", "Grad-CAM"]
    for i, r in enumerate(rows):
        lim = max(1e-6, np.abs(r["shap"]).max())
        shap_map = r["shap"][r["segs"]]
        panels = [r["arr"], panel_lime(r["arr"], r["segs"], r["lime"]), None, None]
        for j, ax in enumerate(axes[i]):
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if j < 2:
                ax.imshow(panels[j])
            elif j == 2:
                ax.imshow(r["arr"], alpha=0.35)
                ax.imshow(shap_map, cmap=DIVERGING, vmin=-lim, vmax=lim, alpha=0.75)
            else:
                ax.imshow(r["arr"])
                rgba = np.zeros((*r["cam"].shape, 4))
                rgba[..., :3] = matplotlib.colors.to_rgb(BLUE)
                rgba[..., 3] = 0.75 * r["cam"]
                ax.imshow(rgba)
            if i == 0:
                ax.set_title(heads[j], fontsize=11, loc="left")
        ok = "✓" if r["true"] == r["pred"] else "✗"
        axes[i, 0].set_ylabel(f"{r['meme_id']}\ntrue {r['true']}\npred {r['pred']} {r['conf']:.0%} {ok}",
                              rotation=0, ha="right", va="center", fontsize=10, color=INK, labelpad=8)
    fig.suptitle(title, x=0.01, ha="left", fontsize=14, fontweight="bold", color=INK)
    fig.text(0.01, 0.003, "SHAP: blue regions raise the predicted emotion, red regions lower it. "
             "Masked regions are filled with the mean colour.", fontsize=9, color=INK_2)
    fig.tight_layout(rect=(0, 0.01, 1, 0.97))
    fig.savefig(path, dpi=140)
    plt.close(fig)


def run_images(an, ds, test_pred, out_dir, n_per_class, n_errors, n_faith, lime_samples, shap_samples, seed):
    ex = ImageRegionExplainer(an)
    name_to_idx = {s["image_name"]: i for i, s in enumerate(ds.samples)}
    emo = an.emotions
    lab = test_pred[test_pred["overall_sentiment_true"] != -100].copy()
    lab["correct"] = lab["overall_sentiment_true"] == lab["overall_sentiment_pred"]

    def explain(name):
        i = name_to_idx[name]
        s = ds.samples[i]
        enc = an.encode_text([s["primary_text"]])
        with torch.no_grad():
            T = an.model.text_encoder(enc["input_ids"], attention_mask=enc["attention_mask"])
        arr, segs = ex.load(s["image_path"])
        p = ex.probs(arr[None], T)[0]
        target = int(p.argmax())
        lime_w = ex.lime(arr, segs, T, target, n_samples=lime_samples, seed=seed)
        shap_w = ex.shap(arr, segs, T, target, n_samples=shap_samples)
        cam_w, cam = ex.cam_regions(s["image_path"], s["primary_text"], target, segs)
        return dict(arr=arr, segs=segs, T=T, target=target, conf=float(p[target]),
                    lime=lime_w, shap=shap_w, cam_w=cam_w, cam=cam)

    def row_for(name, r):
        t = lab[lab["image_name"] == name].iloc[0]
        return dict(r, meme_id=t["meme_id"], true=emo[int(t["overall_sentiment_true"])], pred=emo[r["target"]])

    figs_dir = out_dir / "image_explanations"
    figs_dir.mkdir(parents=True, exist_ok=True)

    # Figure 1: most confident correct meme(s) per emotion
    correct_rows, missing = [], []
    for c, e in enumerate(emo):
        d = lab[(lab["correct"]) & (lab["overall_sentiment_pred"] == c)].sort_values("overall_sentiment_conf", ascending=False)
        if d.empty:
            missing.append(e)
        for name in d["image_name"].head(n_per_class):
            correct_rows.append(row_for(name, explain(name)))
    if correct_rows:
        draw_explanations(correct_rows, figs_dir / "image_regions_correct.png",
                          "Image regions behind correct emotion predictions (test set)")

    # Figure 2: most confident mistakes
    err_names = lab[~lab["correct"]].sort_values("overall_sentiment_conf", ascending=False)["image_name"].head(n_errors)
    err_rows = [row_for(n, explain(n)) for n in err_names]
    if err_rows:
        draw_explanations(err_rows, figs_dir / "image_regions_errors.png",
                          "Image regions behind the most confident emotion mistakes (test set)")

    # Region deletion faithfulness on a random sample of test memes
    rng = np.random.default_rng(seed)
    sample = rng.choice(test_pred["image_name"].values, size=min(n_faith, len(test_pred)), replace=False)
    drops = defaultdict(list)
    agree = []
    for name in tqdm(sample, desc="Image region faithfulness"):
        r = explain(name)
        for m, w in [("lime", r["lime"]), ("shap", r["shap"]), ("gradcam", r["cam_w"])]:
            drops[m].append(ex.deletion(r["arr"], r["segs"], r["T"], r["target"], w))
        rand = [ex.deletion(r["arr"], r["segs"], r["T"], r["target"], rng.random(r["segs"].max() + 1))
                for _ in range(3)]
        drops["random"].append(float(np.mean(rand)))
        from scipy.stats import spearmanr
        agree.append({
            "lime_vs_shap": spearmanr(r["lime"], r["shap"]).statistic,
            "lime_vs_gradcam": spearmanr(r["lime"], r["cam_w"]).statistic,
            "shap_vs_gradcam": spearmanr(r["shap"], r["cam_w"]).statistic,
        })
    faith = {
        "n_memes": len(sample),
        "regions_removed": 5,
        "approx_superpixels_per_image": ex.n_segments,
        "mean_prob_drop": {m: round(float(np.mean(v)), 4) for m, v in drops.items()},
        "gain_over_random": {m: round(float(np.mean(v)) - float(np.mean(drops["random"])), 4)
                             for m, v in drops.items() if m != "random"},
        "mean_spearman_agreement": {k: round(float(np.nanmean([a[k] for a in agree])), 3) for k in agree[0]},
        "classes_without_a_correct_test_prediction": missing,
        "notes": "Drop = predicted-emotion probability before minus after filling the top-5 superpixels "
                 "with the mean colour. Higher is more faithful. Random = 5 random superpixels, 3 draws.",
    }
    with open(out_dir / "image_region_faithfulness.json", "w", encoding="utf-8") as f:
        json.dump(faith, f, indent=2)
    return faith


# ---------------------------------------------------------------------------
# Step 5: error spreadsheet
# ---------------------------------------------------------------------------
def build_error_sheet(test_pred, words_df, meme_attr, emotions, class_counts, out_path):
    df = test_pred.merge(meme_attr, on="image_name", how="left")
    lab = df[df["overall_sentiment_true"] != -100]
    errs = lab[lab["overall_sentiment_true"] != lab["overall_sentiment_pred"]].copy()

    wsum = words_df.groupby("image_name")

    def top3(name, emotion):
        if name not in wsum.groups:
            return ""
        g = wsum.get_group(name).sort_values(f"attr_{emotion}", ascending=False)
        g = g[g[f"attr_{emotion}"] > 0].head(3)
        return ", ".join(f"{w} ({v:+.2f})" for w, v in zip(g["word"], g[f"attr_{emotion}"]))

    rare = {e for e, n in class_counts.items() if n < 200}
    records = []
    for _, r in errs.iterrows():
        probs = np.array([r[f"p_{e}"] for e in emotions])
        order = np.argsort(-probs)
        t, p = int(r["overall_sentiment_true"]), int(r["overall_sentiment_pred"])
        true_rank = int(np.where(order == t)[0][0]) + 1
        margin = probs[order[0]] - probs[order[1]]
        share = r["overall_sentiment_text_share"]
        cats = []
        if emotions[p] == "Happy":
            cats.append("Majority-class bias (predicted Happy)")
        if true_rank == 2:
            cats.append("True emotion was the runner-up")
        if margin < 0.10:
            cats.append("Near tie (margin < 0.10)")
        if probs[p] < 0.40:
            cats.append("Low confidence (< 40%)")
        if share < 0.10:
            cats.append("Text barely used (text share < 10%)")
        if share > 0.90:
            cats.append("Image barely used (text share > 90%)")
        if (0 if pd.isna(r["n_words"]) else r["n_words"]) < 3:
            cats.append("Little or no text (< 3 words)")
        if r["language"] == "Manglish":
            cats.append("Code-mixed (Manglish)")
        if emotions[t] in rare:
            cats.append(f"Rare class ({emotions[t]})")
        other_wrong = [TASK_NAMES[k] for k in HEADS if k != "overall_sentiment"
                       and r[f"{k}_true"] != -100 and r[f"{k}_true"] != r[f"{k}_pred"]]
        records.append({
            "Meme_ID": r["meme_id"], "Image_Filename": r["image_name"], "Language": r["language"],
            "Meme text": r["text"], "English translation": r["translation"],
            "True emotion": emotions[t], "Predicted emotion": emotions[p],
            "Confidence": round(float(probs[p]), 3), "P(true emotion)": round(float(probs[t]), 3),
            "Rank of true emotion": true_rank, "Runner-up": emotions[order[1]],
            "Text share (%)": round(share * 100, 1),
            "Top words → predicted": top3(r["image_name"], emotions[p]),
            "Top words → true": top3(r["image_name"], emotions[t]),
            "Other tasks also wrong": ", ".join(other_wrong),
            "Auto categories": "; ".join(cats),
            "Manual category": "", "Notes": "",
        })
    err_df = pd.DataFrame(records).sort_values(["True emotion", "Confidence"], ascending=[True, False])

    # Summary tables
    cat_counts = defaultdict(int)
    for c in err_df["Auto categories"]:
        for x in filter(None, c.split("; ")):
            cat_counts[x] += 1
    cat_df = pd.DataFrame(sorted(cat_counts.items(), key=lambda kv: -kv[1]), columns=["Auto category", "Errors"])
    cat_df["% of errors"] = (cat_df["Errors"] / max(1, len(err_df)) * 100).round(1)
    cm = confusion_matrix(lab["overall_sentiment_true"], lab["overall_sentiment_pred"], labels=range(len(emotions)))
    cm_df = pd.DataFrame(cm, index=[f"true {e}" for e in emotions], columns=[f"pred {e}" for e in emotions])

    all_df = df[["meme_id", "image_name", "language", "text"] +
                [c for t in HEADS for c in (f"{t}_true", f"{t}_pred", f"{t}_conf", f"{t}_text_share")]].copy()
    for t in HEADS:
        labels = emotions if t == "overall_sentiment" else ["No", "Yes"]
        for c in (f"{t}_true", f"{t}_pred"):
            all_df[c] = all_df[c].map(lambda v: labels[v] if 0 <= v < len(labels) else "(no label)")
    all_df.columns = [c.replace("overall_sentiment", "emotion").replace("motivational", "irony") for c in all_df.columns]

    readme = pd.DataFrame({"Item": [
        "What this is", "Rows", "Text share (%)", "Top words", "Auto categories", "Manual category",
        "Split", "Model"], "Description": [
        "Every test meme whose emotion prediction is wrong, for the S7 error table.",
        f"{len(err_df)} misclassified of {len(lab)} labelled test memes (Disgust memes have no label in this model).",
        "Share of the emotion prediction owed to the text, from an exact 2-player Shapley split (text vs image). "
        "Baselines: empty text, mean-colour image.",
        "Words with the highest Integrated Gradients attribution toward that emotion (fusion model, 64 steps).",
        "Filled in automatically from the numbers. A meme can have several.",
        "Pick one from the dropdown after looking at the meme (sarcasm, cultural reference, label ambiguity, ...).",
        "This project's seeded split (15% test, seed in utils/config.py). Replace with S3's frozen split when available.",
        "checkpoints/best_model.pth (ViT + MuRIL fusion, 5 heads).",
    ]})

    with pd.ExcelWriter(out_path, engine="openpyxl") as xw:
        readme.to_excel(xw, sheet_name="README", index=False)
        err_df.to_excel(xw, sheet_name="Emotion errors", index=False)
        cat_df.to_excel(xw, sheet_name="Summary", index=False)
        cm_df.to_excel(xw, sheet_name="Summary", startrow=len(cat_df) + 3)
        all_df.to_excel(xw, sheet_name="All test predictions", index=False)

    _format_workbook(out_path, len(err_df))
    return err_df, cat_df, cm_df


def _format_workbook(path, n_err):
    from openpyxl import load_workbook
    from openpyxl.styles import Font, PatternFill, Alignment
    from openpyxl.worksheet.datavalidation import DataValidation
    wb = load_workbook(path)
    head_fill = PatternFill("solid", fgColor="EEF1F5")
    widths = {"README": {"A": 18, "B": 110},
              "Emotion errors": {"A": 11, "B": 18, "C": 11, "D": 45, "E": 45, "F": 12, "G": 12, "H": 11, "I": 11,
                                 "J": 10, "K": 11, "L": 10, "M": 34, "N": 34, "O": 22, "P": 50, "Q": 26, "R": 30},
              "Summary": {"A": 42, "B": 12, "C": 12, "D": 12, "E": 12, "F": 12, "G": 12}}
    for ws in wb.worksheets:
        for cell in ws[1]:
            cell.font = Font(bold=True, color="191919")
            cell.fill = head_fill
            cell.alignment = Alignment(wrap_text=True, vertical="top")
        ws.freeze_panes = "A2"
        for col, w in widths.get(ws.title, {}).items():
            ws.column_dimensions[col].width = w
        if ws.title in ("README", "Emotion errors"):
            for row in ws.iter_rows(min_row=2):
                for cell in row:
                    cell.alignment = Alignment(wrap_text=True, vertical="top")
    ws = wb["Emotion errors"]
    if n_err:
        dv = DataValidation(type="list", formula1='"' + ",".join(MANUAL_CATEGORIES) + '"', allow_blank=True)
        ws.add_data_validation(dv)
        dv.add(f"Q2:Q{n_err + 1}")
        ws.auto_filter.ref = ws.dimensions
        manual_fill = PatternFill("solid", fgColor="FFF8E1")
        for r in range(2, n_err + 2):
            ws[f"Q{r}"].fill = manual_fill
            ws[f"R{r}"].fill = manual_fill
    wb.save(path)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def md_table(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def write_report(out_dir, summary, tw, tw_lang, lc, cat_df, cm_df, faith):
    L = ["# S7 explainability and error analysis", "",
         "Generated by `s7_analysis.py`. Model: `checkpoints/best_model.pth`. "
         "Split: this project's seeded 15% test set, not yet S3's frozen split.", ""]
    L += ["## Overall test scores", "", md_table(pd.DataFrame(summary["test_scores"]).T.reset_index()
                                                  .rename(columns={"index": "task"})), ""]
    L += ["## Top-10 words per emotion (all memes)", "",
          "Mean Integrated Gradients attribution toward each emotion over memes labelled with it; "
          "words in at least 5 such memes. "
          "Fill in `english_gloss` in the CSV before using in the paper.", ""]
    for e in tw["emotion"].unique():
        d = tw[tw["emotion"] == e]
        L.append(f"**{e}:** " + ", ".join(f"{w} ({v:.3f}, n={n})" for w, v, n in
                                         zip(d["word"], d["mean_attribution"], d["n_memes"])))
        L.append("")
    L += ["## Malayalam vs Manglish", "", md_table(lc.T.reset_index().rename(columns={"index": "metric"})), ""]
    L += ["Top-5 words per emotion within each language:", ""]
    for lang, d in tw_lang.groupby("language"):
        L.append(f"*{lang}*")
        L.append("")
        for e in d["emotion"].unique():
            x = d[(d["emotion"] == e)].head(5)
            L.append(f"- {e}: " + ", ".join(x["word"]))
        L.append("")
    L += ["## Image explanations", ""]
    if faith:
        L += ["Region deletion test (top-5 superpixels filled with the mean colour), "
              f"{faith['n_memes']} random test memes:", "",
              md_table(pd.DataFrame({"method": list(faith["mean_prob_drop"].keys()),
                                     "mean prob. drop": list(faith["mean_prob_drop"].values())})), "",
              "Rank agreement (Spearman) between methods: " +
              ", ".join(f"{k} {v}" for k, v in faith["mean_spearman_agreement"].items()), "",
              "Figures: `image_explanations/image_regions_correct.png`, `image_explanations/image_regions_errors.png`.", ""]
    else:
        L += ["Skipped (`--skip_images`).", ""]
    L += ["## Error analysis (emotion)", "",
          f"{summary['n_emotion_errors']} of {summary['n_labelled_test']} labelled test memes are misclassified. "
          "Automatic categories (a meme can have several):", "", md_table(cat_df), "",
          "Confusion matrix:", "", md_table(cm_df.reset_index().rename(columns={"index": ""})), "",
          "Hand-tag the `Manual category` column in `error_analysis.xlsx`.", ""]
    L += ["## Sanity checks", "",
          f"- Integrated Gradients completeness error (median, predicted class): "
          f"{summary['ig_completeness_median_rel_error']:.3f} with {summary['ig_steps']} steps.",
          f"- Emotion text share on the test set: mean {summary['emotion_text_share_mean']:.1%}, "
          f"median {summary['emotion_text_share_median']:.1%}.", ""]
    (out_dir / "S7_REPORT.md").write_text("\n".join(L), encoding="utf-8")


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="S7 explainability and error analysis")
    ap.add_argument("--out_dir", default="results/s7")
    ap.add_argument("--ig_steps", type=int, default=64)
    ap.add_argument("--skip_images", action="store_true")
    ap.add_argument("--per_class", type=int, default=1, help="Correct memes per emotion in the image figure")
    ap.add_argument("--n_errors", type=int, default=6, help="Mistakes in the image error figure")
    ap.add_argument("--n_faith", type=int, default=60, help="Test memes for the image region deletion test")
    ap.add_argument("--lime_samples", type=int, default=1000)
    ap.add_argument("--shap_samples", type=int, default=1000)
    ap.add_argument("--max_memes", type=int, default=None, help="Debug: only the first N memes")
    args = ap.parse_args()

    config = default_config
    set_seed(config.seed)
    device = get_device(config.device)
    out_dir = _project_root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    all_df = pd.read_excel(config.annotations_xlsx)
    test_names = set(all_df.sample(frac=0.15, random_state=config.seed)["Image_Filename"].astype(str).str.strip())
    id_of = dict(zip(all_df["Image_Filename"].astype(str).str.strip(), all_df["Meme_ID"]))
    emo_col = "Emotion (Happy/Sad/Angry/Fear/Surprise/Neutral)"
    class_counts = all_df[emo_col].astype(str).str.strip().str.capitalize().value_counts().to_dict()

    if args.max_memes:
        all_df = all_df.head(args.max_memes)
    tokenizer = AutoTokenizer.from_pretrained(config.text_model_name)
    model = load_classifier(config, device)
    an = Analyzer(model, tokenizer, device, config)
    emotions = an.emotions

    ds = MalayalamMemeDataset(df=all_df, images_dir=config.memes_400_dir, tokenizer=tokenizer,
                              label_mappings=config.label_mappings, image_size=config.image_size,
                              max_seq_length=config.max_seq_length, is_training=False)
    print(f"[INFO] {len(ds)} memes, {len(test_names)} in the test split")

    pred, img_feats = run_predictions(an, ds)
    pred["meme_id"] = pred["image_name"].map(id_of)
    pred["split"] = np.where(pred["image_name"].isin(test_names), "test", "train/val")

    words_df, meme_attr = run_word_attributions(an, ds, img_feats, args.ig_steps)
    words_df.to_csv(out_dir / "word_attributions_all.csv", index=False, encoding="utf-8-sig")

    test_pred = pred[pred["split"] == "test"].reset_index(drop=True)
    shap_cols = ["meme_id", "image_name", "language"] + [c for t in HEADS for c in
                                                         (f"{t}_phi_text", f"{t}_phi_image", f"{t}_text_share")]
    test_pred[shap_cols].to_csv(out_dir / "modality_shapley_test.csv", index=False, encoding="utf-8-sig")

    # Top words
    tw = top_words(words_df, emotions)
    tw.to_csv(out_dir / "top_words_per_emotion.csv", index=False, encoding="utf-8-sig")
    plot_top_words(tw, emotions, out_dir / "top_words_per_emotion.png",
                   "Top-10 words per emotion (all memes)")
    tw_lang = []
    for lang in ["Malayalam", "Manglish"]:
        t = top_words(words_df[words_df["language"] == lang], emotions, min_count=3)
        t.insert(0, "language", lang)
        tw_lang.append(t)
        plot_top_words(t, emotions, out_dir / f"top_words_per_emotion_{lang.lower()}.png",
                       f"Top-10 words per emotion ({lang} memes)")
    tw_lang = pd.concat(tw_lang)
    tw_lang.to_csv(out_dir / "top_words_per_emotion_by_language.csv", index=False, encoding="utf-8-sig")

    # Language comparison
    lc = language_comparison(test_pred, meme_attr, words_df, emotions)
    lc.to_csv(out_dir / "language_comparison.csv", index=False)
    plot_language(lc, out_dir / "language_comparison.png")

    # Errors
    err_df, cat_df, cm_df = build_error_sheet(test_pred, words_df, meme_attr, emotions, class_counts,
                                              out_dir / "error_analysis.xlsx")

    # Images
    faith = None
    if not args.skip_images:
        faith = run_images(an, ds, test_pred, out_dir, args.per_class, args.n_errors, args.n_faith,
                           args.lime_samples, args.shap_samples, config.seed)

    lab = test_pred[test_pred["overall_sentiment_true"] != -100]
    test_scores = {TASK_NAMES[t]: {"macro_f1": round(macro_f1(test_pred[f"{t}_true"], test_pred[f"{t}_pred"]), 4),
                                   "accuracy": round(accuracy(test_pred[f"{t}_true"], test_pred[f"{t}_pred"]), 4),
                                   "mean_text_share": round(test_pred[f"{t}_text_share"].mean(), 4)}
                   for t in HEADS}
    summary = {
        "n_memes": len(pred), "n_test": len(test_pred), "n_labelled_test": len(lab),
        "n_emotion_errors": len(err_df),
        "test_scores": test_scores,
        "emotion_pred_distribution_test": {emotions[k]: int(v) for k, v in
                                           lab["overall_sentiment_pred"].value_counts().sort_index().items()},
        "emotion_text_share_mean": float(test_pred["overall_sentiment_text_share"].mean()),
        "emotion_text_share_median": float(test_pred["overall_sentiment_text_share"].median()),
        "ig_steps": args.ig_steps,
        "ig_completeness_median_rel_error": float(meme_attr["ig_completeness_err"].median()),
        "image_region_faithfulness": faith,
    }
    with open(out_dir / "s7_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    write_report(out_dir, summary, tw, tw_lang, lc, cat_df, cm_df, faith)
    print(f"\n[*] Wrote S7 outputs to {out_dir}")
    print(json.dumps({k: v for k, v in summary.items() if k != "image_region_faithfulness"}, indent=2))
    if faith:
        print(json.dumps(faith, indent=2))


if __name__ == "__main__":
    main()
