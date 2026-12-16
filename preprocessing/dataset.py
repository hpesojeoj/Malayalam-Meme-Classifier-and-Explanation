"""
Custom PyTorch Dataset Module for 5-Task Meme Classification
Reads ground-truth annotations from annotations_dataset.xlsx (3,000 memes):
Image_Filename, Meme_Text_Original, Humour, Sarcasm, Offensive, Irony (-> motivational head),
Emotion (-> overall_sentiment head), English translation and Explanation.
Primary text input: Meme_Text_Original (falls back to text_corrected / text_ocr).
"""

import os
from pathlib import Path
from typing import Dict, Any, Optional, List
import logging
import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image

from preprocessing.text_preprocessing import MalayalamTextPreprocessor
from preprocessing.image_preprocessing import get_image_transforms

logger = logging.getLogger(__name__)


class MalayalamMemeDataset(Dataset):
    """
    PyTorch Dataset returning multimodal representations and ground truth annotations
    across 5 dimensions: Humour, Sarcasm, Offensive, Motivational, and Overall Sentiment.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        images_dir: Path,
        tokenizer: Any,
        label_mappings: Dict[str, Dict[str, int]],
        image_size: int = 224,
        max_seq_length: int = 64,
        is_training: bool = False,
    ):
        self.images_dir = Path(images_dir)
        self.tokenizer = tokenizer
        self.label_mappings = label_mappings
        self.max_seq_length = max_seq_length
        self.is_training = is_training
        self.transform = get_image_transforms(image_size=image_size, is_training=is_training)
        self.preprocessor = MalayalamTextPreprocessor()

        self.samples = self._prepare_samples(df)

    def _prepare_samples(self, df: pd.DataFrame) -> List[Dict[str, Any]]:
        valid_samples = []

        # Candidate search directories for images
        candidate_dirs = [
            self.images_dir,
            self.images_dir.parent / "memes_dataset_400",
            self.images_dir.parent / "memes_dataset_400" / "memes_dataset_400",
            self.images_dir.parent / "test_cases",
            self.images_dir.parent / "images",
        ]

        for idx, row in df.iterrows():
            img_name = str(row.get("Image_Filename") or row.get("image_name") or "").strip()
            if not img_name or img_name.lower() == "nan":
                continue

            img_path = None
            for c_dir in candidate_dirs:
                if c_dir.exists():
                    candidate_p = c_dir / img_name
                    if candidate_p.exists():
                        img_path = candidate_p
                        break

            if img_path is None:
                # Also check direct path
                if Path(img_name).exists():
                    img_path = Path(img_name)
                else:
                    logger.warning(f"Image {img_name} not found in any candidate directory. Skipping.")
                    continue

            # Original OCR / Meme text and corrected text
            meme_text_orig = str(row.get("Meme_Text_Original", "")).strip() if pd.notna(row.get("Meme_Text_Original")) else ""
            text_ocr = str(row.get("text_ocr", "")).strip() if pd.notna(row.get("text_ocr")) else ""
            text_corr = str(row.get("text_corrected", "")).strip() if pd.notna(row.get("text_corrected")) else ""
            translation = str(row.get("English Translation of Meme_Text", "")).strip() if pd.notna(row.get("English Translation of Meme_Text")) else ""
            explanation = str(row.get("Explanation", "")).strip() if pd.notna(row.get("Explanation")) else ""
            language = str(row.get("Language (Malayalam/English/Manglish)", "")).strip() if pd.notna(row.get("Language (Malayalam/English/Manglish)")) else ""

            # Use Meme_Text_Original as primary if available, otherwise text_corrected / text_ocr
            if meme_text_orig:
                primary_text = meme_text_orig
            elif text_corr:
                primary_text = text_corr
            else:
                primary_text = text_ocr

            cleaned_text = self.preprocessor.clean(primary_text)

            # Map 5 target categories (use -100 for missing values to support masked loss)
            def map_target(task_name, candidates):
                for col in candidates:
                    val = row.get(col)
                    if pd.notna(val):
                        val_str = str(val).strip().lower()
                        if val_str in self.label_mappings[task_name]:
                            return self.label_mappings[task_name][val_str]
                return -100

            humour_label = map_target("humour", ["Humour", "humour"])
            sarcasm_label = map_target("sarcasm", ["Sarcasm", "sarcasm"])
            offensive_label = map_target("offensive", ["Offensive", "offensive"])
            # Irony maps to motivational head
            motivational_label = map_target("motivational", ["Irony", "irony", "motivational", "Motivational"])
            # Emotion maps to sentiment head
            sentiment_label = map_target("overall_sentiment", [
                "Emotion (Happy/Sad/Angry/Fear/Surprise/Neutral)",
                "Emotion", "emotion", "overall_sentiment", "sentiment"
            ])

            valid_samples.append({
                "image_name": img_name,
                "image_path": str(img_path),
                "text_ocr": text_ocr or meme_text_orig,
                "text_corrected": text_corr,
                "primary_text": cleaned_text,
                "translation": translation,
                "explanation": explanation,
                "language": language,
                "humour_label": humour_label,
                "sarcasm_label": sarcasm_label,
                "offensive_label": offensive_label,
                "motivational_label": motivational_label,
                "sentiment_label": sentiment_label,
            })

        logger.info(f"Loaded {len(valid_samples)} valid samples out of {len(df)} rows.")
        return valid_samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self.samples[idx]

        # Load image
        try:
            pil_img = Image.open(item["image_path"]).convert("RGB")
            image_tensor = self.transform(pil_img)
        except Exception as e:
            logger.error(f"Error loading image {item['image_path']}: {e}")
            image_tensor = torch.zeros(3, 224, 224)

        # Tokenize primary text
        text_to_encode = item["primary_text"] if item["primary_text"] else "[PAD]"

        if self.tokenizer is not None:
            encoding = self.tokenizer(
                text_to_encode,
                padding="max_length",
                truncation=True,
                max_length=self.max_seq_length,
                return_tensors="pt",
            )
            input_ids = encoding["input_ids"].squeeze(0)
            attention_mask = encoding["attention_mask"].squeeze(0)
        else:
            input_ids = torch.zeros(self.max_seq_length, dtype=torch.long)
            attention_mask = torch.zeros(self.max_seq_length, dtype=torch.long)

        return {
            "image": image_tensor,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "humour_label": torch.tensor(item["humour_label"], dtype=torch.long),
            "sarcasm_label": torch.tensor(item["sarcasm_label"], dtype=torch.long),
            "offensive_label": torch.tensor(item["offensive_label"], dtype=torch.long),
            "motivational_label": torch.tensor(item["motivational_label"], dtype=torch.long),
            "sentiment_label": torch.tensor(item["sentiment_label"], dtype=torch.long),
            "image_path": item["image_path"],
            "image_name": item["image_name"],
            "text_ocr": item["text_ocr"],
            "text_corrected": item["text_corrected"],
            "explanation": item.get("explanation", ""),
            "translation": item.get("translation", ""),
            "primary_text": item.get("primary_text", ""),
        }
