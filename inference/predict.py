"""
End-to-End 5-Task Inference Pipeline
Performs:
1. Loads meme image and text (runtime input, or OCR when no text is given)
2. Tokenizes text using MuRIL
3. Preprocesses image for ViT
4. Multimodal feature fusion
5. Predicts all 5 tasks: Humour, Sarcasm, Offensive, Motivational, Overall Sentiment
6. Generates LIME, SHAP, and Grad-CAM for the chosen task(s)
"""

import sys
from pathlib import Path
from typing import Dict, Any, Optional, Union

# Ensure project root is in sys.path
_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from PIL import Image
import torch
import torch.nn.functional as F

from utils.config import Config, default_config
from utils.seed import get_device
from preprocessing.ocr import MalayalamOCR
from preprocessing.ocr_postprocess import OCRPostConfig, load_training_vocab, load_blocklist, OCR_BLOCKLIST_PATH
from preprocessing.text_preprocessing import MalayalamTextPreprocessor
from preprocessing.image_preprocessing import get_image_transforms
from models.multitask_model import MalayalamMemeMultiTaskModel
from explainability.lime_explainer import MalayalamMemeLimeExplainer
from explainability.shap_explainer import MalayalamMemeShapExplainer
from explainability.gradcam import VisionGradCAM
from explainability.explanation import generate_combined_explanation

try:
    from transformers import AutoTokenizer
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False


class MalayalamMemePredictor:
    """
    Inference engine for 5-task multimodal meme classification.
    """

    def __init__(
        self,
        config: Optional[Config] = None,
        checkpoint_path: Optional[Union[str, Path]] = None,
        device: Optional[torch.device] = None,
    ):
        self.config = config or default_config
        self.device = device or get_device(self.config.device)

        post_cfg = OCRPostConfig.from_config(self.config)
        self.ocr = MalayalamOCR(
            languages=self.config.ocr_languages,
            confidence_threshold=self.config.ocr_confidence_threshold,
            tessdata_dir=self.config.tessdata_dir,
            engine=self.config.ocr_engine,
            post_config=post_cfg,
            vocab=load_training_vocab(self.config) if post_cfg.vocab_max_distance > 0 else None,
            blocklist=load_blocklist(OCR_BLOCKLIST_PATH) if post_cfg.blocklist_share > 0 else None,
        )
        self.text_preprocessor = MalayalamTextPreprocessor()
        self.transform = get_image_transforms(image_size=self.config.image_size, is_training=False)

        self.tokenizer = None
        if TRANSFORMERS_AVAILABLE:
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(self.config.text_model_name)
            except Exception as e:
                print(f"[INFO] AutoTokenizer fallback: {e}")

        # 5-task Model
        self.model = MalayalamMemeMultiTaskModel(
            num_humour_classes=self.config.num_humour_classes,
            num_sarcasm_classes=self.config.num_sarcasm_classes,
            num_offensive_classes=self.config.num_offensive_classes,
            num_motivational_classes=self.config.num_motivational_classes,
            num_sentiment_classes=self.config.num_sentiment_classes,
            text_model_name=self.config.text_model_name,
            vision_model_name=self.config.vision_model_name,
            text_dim=self.config.text_hidden_dim,
            image_dim=self.config.image_hidden_dim,
            fusion_dim=self.config.fusion_dim,
            dropout_prob=0.0,
        ).to(self.device)

        ckpt = checkpoint_path or self.config.best_checkpoint_path
        if Path(ckpt).exists():
            try:
                loaded = torch.load(ckpt, map_location=self.device)
                state_dict = loaded.get("model_state_dict", loaded)
                self.model.load_state_dict(state_dict, strict=False)
                print(f"[*] Loaded trained 5-task weights from {ckpt}")
            except Exception as e:
                print(f"[WARNING] Could not load checkpoint {ckpt}: {e}")

        self.model.eval()

        self.lime_explainer = MalayalamMemeLimeExplainer(
            self.model, self.tokenizer, self.device, self.config.label_mappings, self.config.max_seq_length
        )
        self.shap_explainer = MalayalamMemeShapExplainer(
            self.model, self.tokenizer, self.device, self.config.label_mappings, self.config.max_seq_length
        )
        self.gradcam = VisionGradCAM(self.model, device=self.device)

    def predict(
        self,
        image_path: Union[str, Path],
        text_corrected: Optional[str] = None,
        text_ocr: Optional[str] = None,
        explain_task: str = "humour",
        generate_explanations: bool = True,
        output_dir: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """
        Executes prediction across all 5 tasks and generates explainability for explain_task.
        """
        image_path = Path(image_path)
        output_dir = output_dir or (self.config.results_dir / "explanations" / image_path.stem)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Determine OCR and Corrected Text
        if text_ocr is None and text_corrected is None:
            ocr_res = self.ocr.extract_text(image_path)
            raw_ocr = ocr_res["raw_text"]
            cleaned_ocr = ocr_res["cleaned_text"]
            text_ocr = raw_ocr
            text_corrected = cleaned_ocr
        else:
            text_ocr = str(text_ocr or "")
            text_corrected = str(text_corrected or text_ocr)

        primary_text = text_corrected if text_corrected.strip() else (text_ocr if text_ocr.strip() else "[PAD]")

        # Image tensor
        pil_img = Image.open(image_path).convert("RGB")
        image_tensor = self.transform(pil_img).unsqueeze(0).to(self.device)

        # Tokenize
        if self.tokenizer is not None:
            encoding = self.tokenizer(
                primary_text,
                padding="max_length",
                truncation=True,
                max_length=self.config.max_seq_length,
                return_tensors="pt",
            )
            input_ids = encoding["input_ids"].to(self.device)
            attention_mask = encoding["attention_mask"].to(self.device)
        else:
            input_ids = torch.zeros((1, self.config.max_seq_length), dtype=torch.long, device=self.device)
            attention_mask = torch.ones((1, self.config.max_seq_length), dtype=torch.long, device=self.device)

        # 5-task Predictions
        with torch.no_grad():
            outputs = self.model(image_tensor, input_ids, attention_mask=attention_mask)
            p_humour = F.softmax(outputs["humour_logits"], dim=-1)[0]
            p_sarcasm = F.softmax(outputs["sarcasm_logits"], dim=-1)[0]
            p_offensive = F.softmax(outputs["offensive_logits"], dim=-1)[0]
            p_motivational = F.softmax(outputs["motivational_logits"], dim=-1)[0]
            p_sentiment = F.softmax(outputs["sentiment_logits"], dim=-1)[0]

        def get_pred_dict(probs_tensor, labels_list):
            idx = int(torch.argmax(probs_tensor).item())
            lbl = labels_list[idx] if idx < len(labels_list) else str(idx)
            conf = float(probs_tensor[idx].item())
            probabilities = {
                (labels_list[i] if i < len(labels_list) else str(i)): round(float(p), 4)
                for i, p in enumerate(probs_tensor.tolist())
            }
            return {"label": lbl, "confidence": round(conf, 4), "index": idx, "probabilities": probabilities}

        preds = {
            "humour": get_pred_dict(p_humour, self.config.humour_labels),
            "sarcasm": get_pred_dict(p_sarcasm, self.config.sarcasm_labels),
            "offensive": get_pred_dict(p_offensive, self.config.offensive_labels),
            "motivational": get_pred_dict(p_motivational, self.config.motivational_labels),
            "overall_sentiment": get_pred_dict(p_sentiment, self.config.sentiment_labels),
        }

        # Explainability for chosen task
        lime_res = {"attributions": [], "chart_path": None}
        shap_res = {"attributions": [], "chart_path": None}
        gradcam_path = ""

        if generate_explanations:
            task_key = explain_task if explain_task in preds else "humour"
            target_idx = preds[task_key]["index"]

            # LIME
            lime_res = self.lime_explainer.explain(
                primary_text, image_tensor, task=task_key, target_class_idx=target_idx,
                num_samples=getattr(self.config, "lime_num_samples", 500), output_dir=output_dir,
            )

            # SHAP
            shap_res = self.shap_explainer.explain(
                primary_text, image_tensor, task=task_key, target_class_idx=target_idx,
                output_dir=output_dir, max_evals=getattr(self.config, "shap_max_evals", 1000),
            )

            # Grad-CAM
            cam = self.gradcam.generate_cam(
                image_tensor.clone(), input_ids, attention_mask, task=task_key, target_class_idx=target_idx
            )
            g_file = output_dir / f"gradcam_{task_key}_{preds[task_key]['label']}.png"
            self.gradcam.overlay_cam(str(image_path), cam, g_file)
            gradcam_path = str(g_file)

        # Synthesize summary
        exp_summary = generate_combined_explanation(
            text_ocr=text_ocr,
            text_corrected=text_corrected,
            predictions=preds,
            explained_task=explain_task,
            lime_attributions=lime_res["attributions"],
            shap_attributions=shap_res["attributions"],
            gradcam_path=gradcam_path,
        )

        return {
            "image_name": image_path.name,
            "image_path": str(image_path),
            "text_ocr": text_ocr,
            "text_corrected": text_corrected,
            "humour": preds["humour"],
            "sarcasm": preds["sarcasm"],
            "offensive": preds["offensive"],
            "motivational": preds["motivational"],
            "overall_sentiment": preds["overall_sentiment"],
            "explained_task": explain_task,
            "lime_explanation": lime_res["attributions"],
            "lime_chart_path": lime_res["chart_path"],
            "shap_explanation": shap_res["attributions"],
            "shap_chart_path": shap_res["chart_path"],
            "gradcam_path": gradcam_path,
            "summary": exp_summary["summary"],
            "disclaimer": exp_summary["disclaimer"],
        }


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="5-Task Multimodal Meme Prediction")
    parser.add_argument("--image", type=str, default="data/memes_dataset_400/memes_dataset_400/meme_1802.jpg", help="Path to image file")
    parser.add_argument("--text", type=str, default=None, help="Meme text (optional, uses OCR if omitted)")
    parser.add_argument("--explain", action="store_true", help="Generate Grad-CAM, LIME, and SHAP explanations")
    parser.add_argument("--task", type=str, default="humour", help="Task to explain (default: humour)")
    args = parser.parse_args()

    predictor = MalayalamMemePredictor()
    res = predictor.predict(
        image_path=args.image,
        text_corrected=args.text,
        explain_task=args.task,
        generate_explanations=args.explain,
    )
    print("\n" + "=" * 60)
    print("5-TASK PREDICTION RESULTS:")
    print("=" * 60)
    for t in ["humour", "sarcasm", "offensive", "motivational", "overall_sentiment"]:
        p = res[t]
        print(f"  {t:<18}: {p['label']:<18} (conf: {p['confidence']*100:.1f}%)")
    print("=" * 60)

