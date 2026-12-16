"""
Retrain and/or re-evaluate ONLY the explainability stage, reusing the trained
classifier in checkpoints/best_model.pth (no classifier retraining).

Steps:
  1. Rebuild the same train/test split as train_model.py (seeded 15% hold-out)
  2. Compute gradient x input cue words for every training meme
  3. Fine-tune the T5 explanation generator on (labels + cues -> human explanation)
     with a validation split and early stopping
  4. Evaluate explanation alignment + faithfulness (all 5 tasks, random baselines)
  5. Write results/explainability_evaluation.json and update full_evaluation_summary.json

Examples:
  python train_explainer.py                              # retrain T5 + evaluate
  python train_explainer.py --skip_training              # evaluate current explainer only
  python train_explainer.py --resume --epochs 10         # continue a paused run
  python train_explainer.py --explainer_model google/mt5-small --lr 5e-4
  python train_explainer.py --max_eval_samples 50        # quicker evaluation
"""

import sys
import json
import argparse
from pathlib import Path

_project_root = Path(__file__).resolve().parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import pandas as pd
import torch
from transformers import AutoTokenizer

from utils.config import default_config
from utils.seed import set_seed, get_device
from preprocessing.dataset import MalayalamMemeDataset
from models.multitask_model import MalayalamMemeMultiTaskModel
from explainability.explanation_engine import MultimodalExplainabilityEngine, train_explanation_generator
from explainability.xai_pipeline import compute_cue_map, evaluate_xai, print_xai_summary


def load_classifier(config, device) -> MalayalamMemeMultiTaskModel:
    model = MalayalamMemeMultiTaskModel(
        num_humour_classes=config.num_humour_classes,
        num_sarcasm_classes=config.num_sarcasm_classes,
        num_offensive_classes=config.num_offensive_classes,
        num_motivational_classes=config.num_motivational_classes,
        num_sentiment_classes=config.num_sentiment_classes,
        text_model_name=config.text_model_name,
        vision_model_name=config.vision_model_name,
        text_dim=config.text_hidden_dim,
        image_dim=config.image_hidden_dim,
        fusion_dim=config.fusion_dim,
        dropout_prob=0.0,
    )
    ckpt = config.best_checkpoint_path
    if not Path(ckpt).exists():
        raise FileNotFoundError(f"{ckpt} not found. Run train_model.py first.")
    loaded = torch.load(ckpt, map_location="cpu")
    state = loaded.get("model_state_dict", loaded)
    result = model.load_state_dict(state, strict=False)
    if result.missing_keys:
        print(f"[WARNING] {len(result.missing_keys)} weights missing from checkpoint, e.g. {result.missing_keys[:3]}")
    print(f"[*] Loaded classifier from {ckpt}")
    return model.to(device).eval()


def main():
    parser = argparse.ArgumentParser(description="Retrain / re-evaluate the explainability stage only")
    parser.add_argument("--explainer_model", type=str, default=None,
                        help="Seq2seq base model (default: config.explainer_base_model, google/flan-t5-base)")
    parser.add_argument("--epochs", type=int, default=None, help="Max T5 epochs (default: config.explainer_epochs)")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--skip_training", action="store_true", help="Evaluate the existing explainer only")
    parser.add_argument("--resume", action="store_true",
                        help="Continue fine-tuning the saved checkpoints/explainer_t5 instead of starting from the base model")
    parser.add_argument("--max_eval_samples", type=int, default=None, help="Limit test memes evaluated")
    args = parser.parse_args()

    config = default_config
    if args.explainer_model:
        config.explainer_base_model = args.explainer_model
    if args.epochs:
        config.explainer_epochs = args.epochs

    set_seed(config.seed)
    device = get_device(config.device)
    print(f"Device: {device}")

    # Same split as train_model.py
    all_df = pd.read_excel(config.annotations_xlsx)
    test_df = all_df.sample(frac=0.15, random_state=config.seed)
    train_df = all_df.drop(test_df.index).reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)
    print(f"[INFO] {len(train_df)} train rows / {len(test_df)} test rows")

    tokenizer = AutoTokenizer.from_pretrained(config.text_model_name)
    model = load_classifier(config, device)

    common = dict(
        tokenizer=tokenizer, label_mappings=config.label_mappings,
        image_size=config.image_size, max_seq_length=config.max_seq_length, is_training=False,
    )
    test_ds = MalayalamMemeDataset(df=test_df, images_dir=config.test_cases_dir, **common)
    explainer_dir = config.checkpoints_dir / "explainer_t5"

    if not args.skip_training:
        train_ds = MalayalamMemeDataset(df=train_df, images_dir=config.memes_400_dir, **common)
        cue_engine = MultimodalExplainabilityEngine(model=model, tokenizer=tokenizer, device=device, config=None)
        train_cues = compute_cue_map(
            cue_engine, train_ds.samples, image_size=config.image_size,
            max_length=config.max_seq_length, desc="Train cue words",
        )
        # Free GPU memory for T5 fine-tuning; the classifier isn't needed until evaluation
        model.to("cpu")
        if device.type == "cuda":
            torch.cuda.empty_cache()
        resume = args.resume and (explainer_dir / "model.safetensors").exists()
        if args.resume and not resume:
            print("[WARNING] --resume given but no saved explainer found; training from the base model.")
        train_explanation_generator(
            train_df, explainer_dir, device=device,
            base_model_name=str(explainer_dir) if resume else config.explainer_base_model,
            epochs=config.explainer_epochs, batch_size=args.batch_size, lr=args.lr,
            cues_by_image=train_cues, patience=config.explainer_patience, seed=config.seed,
            resume=resume,
        )
        del cue_engine
        if device.type == "cuda":
            torch.cuda.empty_cache()
        model.to(device)

    engine = MultimodalExplainabilityEngine(
        model=model, tokenizer=tokenizer, device=device, config=config, explainer_dir=explainer_dir
    )
    if engine.explainer_model is None:
        print("[WARNING] No explainer checkpoint loaded; alignment scores use the template fallback.")

    xai = evaluate_xai(engine, test_ds, config, max_samples=args.max_eval_samples)

    out_path = config.results_dir / "explainability_evaluation.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(xai, f, indent=2, ensure_ascii=False)
    print(f"\n[*] Saved explainability metrics to {out_path}")
    print_xai_summary(xai)

    summary_path = config.results_dir / "full_evaluation_summary.json"
    if summary_path.exists():
        with open(summary_path, encoding="utf-8") as f:
            summary = json.load(f)
        summary["explainability"] = xai
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print(f"[*] Updated explainability section of {summary_path}")


if __name__ == "__main__":
    main()
