"""
Terminal CLI for 5-Task Multimodal Malayalam Meme Classification.
Academic BTech S7 CSE Capstone Research Project.

Usage Examples:
    # 1. Run inference on the first meme in the dataset folder:
    python run_inference.py

    # 2. Run on a specific meme:
    python run_inference.py --image "data/memes_dataset_400/memes_dataset_400/meme_1802.jpg"

    # 3. Provide custom text (skips OCR):
    python run_inference.py --image meme_1802.jpg --text "My custom meme caption"

    # 4. Generate XAI explanations (Grad-CAM, LIME, SHAP):
    python run_inference.py --image meme_1802.jpg --explain --task humour

    # 5. Interactive terminal mode:
    python run_inference.py --interactive
"""

import os
import sys
import argparse
from pathlib import Path
import pandas as pd
from typing import Optional, Dict, Any

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure UTF-8 output encoding for Malayalam Unicode support on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from inference.predict import MalayalamMemePredictor
from utils.config import default_config


def draw_bar(confidence: float, width: int = 15) -> str:
    """Returns a visual Unicode progress bar for confidence values."""
    filled = int(round(confidence * width))
    filled = max(0, min(width, filled))
    return "█" * filled + "░" * (width - filled)


def get_ground_truth(image_name: str, labels_csv_path: Optional[Path] = None) -> Optional[Dict[str, str]]:
    """Retrieves ground truth annotations from annotations_dataset.xlsx, testcases, or labels.csv."""
    if default_config.annotations_xlsx.exists():
        try:
            df = pd.read_excel(default_config.annotations_xlsx)
            m = df[df["Image_Filename"] == image_name]
            if not m.empty:
                r = m.iloc[0]
                return {
                    "text_ocr": str(r.get("Meme_Text_Original", "")),
                    "text_corrected": str(r.get("English Translation of Meme_Text", "")),
                    "humour": str(r.get("Humour", "N/A")),
                    "sarcasm": str(r.get("Sarcasm", "N/A")),
                    "offensive": str(r.get("Offensive", "N/A")),
                    "motivational": str(r.get("Irony", "N/A")),
                    "overall_sentiment": str(r.get("Emotion (Happy/Sad/Angry/Fear/Surprise/Neutral)", "N/A")),
                }
        except Exception:
            pass

    if default_config.testcases_xlsx.exists():
        try:
            df = pd.read_excel(default_config.testcases_xlsx)
            m = df[df["Image_Filename"] == image_name]
            if not m.empty:
                r = m.iloc[0]
                return {
                    "text_ocr": str(r.get("Meme_Text_Original", "")),
                    "text_corrected": str(r.get("English Translation of Meme_Text", "")),
                    "humour": str(r.get("Humour", "N/A")),
                    "sarcasm": str(r.get("Sarcasm", "N/A")),
                    "offensive": str(r.get("Offensive", "N/A")),
                    "motivational": str(r.get("Irony", "N/A")),
                    "overall_sentiment": str(r.get("Emotion (Happy/Sad/Angry/Fear/Surprise/Neutral)", "N/A")),
                }
        except Exception:
            pass

    csv_path = labels_csv_path or default_config.labels_csv
    if csv_path.exists():
        try:
            df = pd.read_csv(csv_path)
            match = df[df["image_name"] == image_name]
            if not match.empty:
                row = match.iloc[0]
                return {
                    "text_ocr": str(row.get("text_ocr", "")),
                    "text_corrected": str(row.get("text_corrected", "")),
                    "humour": str(row.get("humour", "N/A")),
                    "sarcasm": str(row.get("sarcasm", "N/A")),
                    "offensive": str(row.get("offensive", "N/A")),
                    "motivational": str(row.get("motivational", "N/A")),
                    "overall_sentiment": str(row.get("overall_sentiment", "N/A")),
                }
        except Exception:
            pass
    return None


def print_banner():
    print("=" * 78)
    print("  EXPLAINABLE 5-TASK MULTIMODAL MALAYALAM MEME CLASSIFIER")
    print("  BTech S7 CSE Capstone Project | Vision Transformer (ViT) + Google MuRIL")
    print("=" * 78)


def display_results(result: Dict[str, Any], ground_truth: Optional[Dict[str, str]] = None):
    print("\n" + "-" * 78)
    print(f" MEME IMAGE : {result['image_path']}")
    print(f" OCR TEXT   : {result.get('text_ocr') or '(None)'}")
    print(f" INPUT TEXT : {result.get('text_corrected') or '(None)'}")
    print("-" * 78)

    tasks = [
        ("Humour", "humour"),
        ("Sarcasm", "sarcasm"),
        ("Offensive", "offensive"),
        ("Motivational", "motivational"),
        ("Sentiment", "overall_sentiment"),
    ]

    header = f"{'TASK':<14} | {'PREDICTED LABEL':<18} | {'CONFIDENCE':<10} | {'BAR':<16}"
    if ground_truth:
        header += f" | {'GROUND TRUTH':<15} | {'MATCH':<5}"
    print(header)
    print("-" * len(header))

    for display_name, task_key in tasks:
        pred_info = result[task_key]
        pred_label = pred_info["label"]
        conf = pred_info["confidence"]
        conf_pct = f"{conf * 100:.1f}%"
        bar = draw_bar(conf, width=15)

        row = f"{display_name:<14} | {pred_label:<18} | {conf_pct:<10} | {bar:<16}"
        if ground_truth:
            gt_label = ground_truth.get(task_key, "N/A")
            is_match = "✓ YES" if str(gt_label).strip().lower() == str(pred_label).strip().lower() else "✗ NO"
            row += f" | {gt_label:<15} | {is_match:<5}"
        print(row)

    print("-" * len(header))

    if result.get("summary"):
        print("\n[EXPLANATION SYNTHESIS]")
        print(result["summary"])

    if result.get("gradcam_path"):
        print(f"\n[Grad-CAM Heatmap Saved]: {result['gradcam_path']}")
    if result.get("lime_chart_path"):
        print(f"[LIME Attribution Saved]: {result['lime_chart_path']}")
    if result.get("shap_chart_path"):
        print(f"[SHAP Attribution Saved]: {result['shap_chart_path']}")

    print("\n" + "=" * 78)


def run_single_inference(
    predictor: MalayalamMemePredictor,
    image_path: Optional[str] = None,
    text: Optional[str] = None,
    explain: bool = False,
    explain_task: str = "humour",
):
    path_obj = None
    if image_path:
        candidate = Path(image_path)
        if candidate.exists():
            path_obj = candidate
        elif (default_config.memes_400_dir / image_path).exists():
            path_obj = default_config.memes_400_dir / image_path
        elif (default_config.images_dir / image_path).exists():
            path_obj = default_config.images_dir / image_path

    # Automatic fallback to first available meme in dataset
    if path_obj is None:
        all_imgs = []
        if default_config.memes_400_dir.exists():
            all_imgs = [
                p for p in default_config.memes_400_dir.iterdir()
                if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")
            ]
        if not all_imgs and default_config.images_dir.exists():
            all_imgs = [
                p for p in default_config.images_dir.iterdir()
                if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")
            ]
        if all_imgs:
            path_obj = sorted(all_imgs)[0]
            if image_path:
                print(f"[INFO] '{image_path}' not found. Using sample: {path_obj.name}")
            else:
                print(f"[INFO] No image specified. Using sample: {path_obj.name}")
        else:
            print(f"[ERROR] Could not find image: {image_path} and no dataset images found.")
            return

    # Check ground truth in dataset
    gt = get_ground_truth(path_obj.name, default_config.labels_csv)

    # Use dataset text if user did not provide custom text
    text_ocr = None
    text_corrected = text
    if text is None and gt:
        text_ocr = gt.get("text_ocr")
        text_corrected = gt.get("text_corrected")

    print(f"\n[*] Running 5-Task classification on: {path_obj.name} ...")
    result = predictor.predict(
        image_path=path_obj,
        text_corrected=text_corrected,
        text_ocr=text_ocr,
        explain_task=explain_task,
        generate_explanations=explain,
    )

    display_results(result, ground_truth=gt)


def main():
    parser = argparse.ArgumentParser(
        description="Run 5-Task Multimodal Malayalam Meme Classification in Terminal."
    )
    parser.add_argument(
        "--image",
        type=str,
        default=None,
        help="Path to meme image, or a file name in the dataset folder (e.g. meme_1802.jpg)",
    )
    parser.add_argument(
        "--text",
        type=str,
        default=None,
        help="Optional text string. If omitted, uses OCR or dataset annotations.",
    )
    parser.add_argument(
        "--explain",
        action="store_true",
        help="Generate Grad-CAM, LIME, and SHAP visual explanations.",
    )
    parser.add_argument(
        "--task",
        type=str,
        default="humour",
        choices=["humour", "sarcasm", "offensive", "motivational", "overall_sentiment"],
        help="Annotation task to generate explanations for (default: humour).",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Launch interactive terminal mode to test multiple memes sequentially.",
    )

    args = parser.parse_args()

    print_banner()
    print("[*] Initializing Malayalam Meme Predictor (loading ViT + MuRIL)...")
    predictor = MalayalamMemePredictor()

    if args.interactive:
        print("\n[INFO] Entering Interactive Mode. Type 'exit' or 'q' to quit.")
        while True:
            try:
                user_input = input("\nEnter image path or image name (e.g. meme_1802.jpg) [q to quit]: ").strip()
                if not user_input or user_input.lower() in ("q", "exit", "quit"):
                    print("Exiting interactive inference.")
                    break

                custom_text = input("Enter meme text (press Enter to auto-detect/use dataset): ").strip()
                if not custom_text:
                    custom_text = None

                exp_choice = input("Generate XAI explanations? (y/N): ").strip().lower()
                do_explain = exp_choice in ("y", "yes")

                run_single_inference(
                    predictor,
                    image_path=user_input,
                    text=custom_text,
                    explain=do_explain,
                    explain_task=args.task,
                )
            except (KeyboardInterrupt, EOFError):
                print("\nInterrupted. Exiting.")
                break
    else:
        run_single_inference(
            predictor,
            image_path=args.image,
            text=args.text,
            explain=args.explain,
            explain_task=args.task,
        )


if __name__ == "__main__":
    main()
