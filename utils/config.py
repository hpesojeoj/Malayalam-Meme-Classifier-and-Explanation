"""
Project Configuration Module
Configurable settings for the 5-task multi-task learning architecture:
Humour, Sarcasm, Offensive, Motivational, and Overall Sentiment.
"""

import os
import json
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict, Any


@dataclass
class Config:
    # -----------------------------
    # Project Paths
    # -----------------------------
    project_root: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent)
    data_dir: Path = field(init=False)
    raw_dir: Path = field(init=False)
    processed_dir: Path = field(init=False)
    images_dir: Path = field(init=False)
    labels_csv: Path = field(init=False)
    results_dir: Path = field(init=False)
    dataset_analysis_dir: Path = field(init=False)
    checkpoints_dir: Path = field(init=False)

    # -----------------------------
    # -----------------------------
    # 5 Annotation Tasks & Class Labels (Ground-Truth from annotations_dataset.xlsx)
    # -----------------------------
    humour_labels: List[str] = field(default_factory=lambda: [
        "No",
        "Yes"
    ])
    sarcasm_labels: List[str] = field(default_factory=lambda: [
        "No",
        "Yes"
    ])
    offensive_labels: List[str] = field(default_factory=lambda: [
        "No",
        "Yes"
    ])
    irony_labels: List[str] = field(default_factory=lambda: [
        "No",
        "Yes"
    ])
    emotion_labels: List[str] = field(default_factory=lambda: [
        "Happy",
        "Neutral",
        "Angry",
        "Sad",
        "Surprise",
        "Fear"
    ])

    # Backward compatibility aliases
    motivational_labels: List[str] = field(default_factory=lambda: [
        "No",
        "Yes"
    ])
    sentiment_labels: List[str] = field(default_factory=lambda: [
        "Happy",
        "Neutral",
        "Angry",
        "Sad",
        "Surprise",
        "Fear"
    ])

    # -----------------------------
    # Multi-Task Loss Weights
    # -----------------------------
    humour_weight: float = 1.0
    sarcasm_weight: float = 1.0
    offensive_weight: float = 1.0
    motivational_weight: float = 1.0
    sentiment_weight: float = 1.0

    # -----------------------------
    # Text Model (MuRIL)
    # -----------------------------
    text_model_name: str = "google/muril-base-cased"
    max_seq_length: int = 64
    text_hidden_dim: int = 768
    freeze_text_encoder: bool = False

    # -----------------------------
    # Vision Model (ViT)
    # -----------------------------
    vision_model_name: str = "google/vit-base-patch16-224"
    image_size: int = 224
    image_hidden_dim: int = 768
    freeze_image_encoder: bool = False

    # -----------------------------
    # Multimodal Feature Fusion
    # -----------------------------
    fusion_hidden_dim: int = 512
    dropout_prob: float = 0.3

    # -----------------------------
    # Explainability (XAI)
    # -----------------------------
    # LIME perturbation samples per explanation (more = more stable, slower)
    lime_num_samples: int = 500
    # Upper bound on model evaluations for permutation-sampled SHAP values
    shap_max_evals: int = 1000
    # T5 explanation generator
    explainer_base_model: str = "google/flan-t5-base"
    explainer_epochs: int = 15
    explainer_patience: int = 3
    explainer_num_beams: int = 4

    # -----------------------------
    # Training Hyperparameters
    # -----------------------------
    seed: int = 42
    batch_size: int = 16
    num_epochs: int = 20
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    early_stopping_patience: int = 4
    train_split_ratio: float = 0.70
    eval_split_ratio: float = 0.15
    test_split_ratio: float = 0.15
    mixed_precision: bool = True
    device: str = "auto"

    # -----------------------------
    # OCR Settings
    # -----------------------------
    ocr_engine: str = "surya"
    ocr_languages: List[str] = field(default_factory=lambda: ["mal", "eng"])
    ocr_confidence_threshold: float = 0.3
    # Surya OCR post-processing (see preprocessing/ocr_postprocess.py), tuned by evaluate_ocr.py
    # on 300 training memes. Original behaviour: min_confidence 0.25, everything else off.
    ocr_min_confidence: float = 0.4      # drop low-confidence lines
    ocr_min_rel_height: float = 0.4      # drop lines < 40% of the tallest line's height (watermarks)
    ocr_edge_margin: float = 0.0         # edge filter: tested, did not help
    ocr_edge_rel_height: float = 0.7
    ocr_blocklist_share: float = 0.5     # drop lines that are >= 50% watermark words
    ocr_vocab_max_distance: int = 0      # vocabulary correction: tested, made results worse
    ocr_vocab_min_len: int = 4
    tessdata_dir: Path = field(init=False)

    # New dataset paths
    annotations_xlsx: Path = field(init=False)
    testcases_xlsx: Path = field(init=False)
    memes_400_dir: Path = field(init=False)
    test_cases_dir: Path = field(init=False)

    def __post_init__(self):
        self.data_dir = self.project_root / "data"
        self.raw_dir = self.data_dir / "raw"
        self.processed_dir = self.data_dir / "processed"
        self.images_dir = self.data_dir / "images"
        self.labels_csv = self.data_dir / "labels.csv"
        self.annotations_xlsx = self.data_dir / "annotations_dataset.xlsx"
        self.testcases_xlsx = self.data_dir / "dataset_annotations_testcases.xlsx"
        self.memes_400_dir = self.data_dir / "memes_dataset_400"
        self.test_cases_dir = self.data_dir / "test_cases"

        nested_dataset_dir = self.memes_400_dir / "memes_dataset_400"
        if nested_dataset_dir.exists():
            self.memes_400_dir = nested_dataset_dir
        if not self.annotations_xlsx.exists():
            for candidate in [
                self.memes_400_dir / "annotations_dataset.xlsx",
                self.data_dir / "memes_dataset_400" / "annotations_dataset.xlsx",
            ]:
                if candidate.exists():
                    self.annotations_xlsx = candidate
                    break
        self.results_dir = self.project_root / "results"
        self.dataset_analysis_dir = self.results_dir / "dataset_analysis"
        self.checkpoints_dir = self.project_root / "checkpoints"
        self.tessdata_dir = self.project_root / "tessdata"

        for p in [
            self.data_dir,
            self.raw_dir,
            self.processed_dir,
            self.images_dir,
            self.results_dir,
            self.dataset_analysis_dir,
            self.checkpoints_dir,
        ]:
            p.mkdir(parents=True, exist_ok=True)

    @property
    def fusion_dim(self) -> int:
        return self.fusion_hidden_dim

    # Class counts
    @property
    def num_humour_classes(self) -> int:
        return len(self.humour_labels)

    @property
    def num_sarcasm_classes(self) -> int:
        return len(self.sarcasm_labels)

    @property
    def num_offensive_classes(self) -> int:
        return len(self.offensive_labels)

    @property
    def num_motivational_classes(self) -> int:
        return len(self.motivational_labels)

    @property
    def num_sentiment_classes(self) -> int:
        return len(self.sentiment_labels)

    # Label to ID mappings (supporting lowercase and task aliases)
    @property
    def label_mappings(self) -> Dict[str, Dict[str, int]]:
        return {
            "humour": {lbl: i for i, lbl in enumerate(self.humour_labels)} | {lbl.lower(): i for i, lbl in enumerate(self.humour_labels)},
            "sarcasm": {lbl: i for i, lbl in enumerate(self.sarcasm_labels)} | {lbl.lower(): i for i, lbl in enumerate(self.sarcasm_labels)},
            "offensive": {lbl: i for i, lbl in enumerate(self.offensive_labels)} | {lbl.lower(): i for i, lbl in enumerate(self.offensive_labels)},
            "motivational": {lbl: i for i, lbl in enumerate(self.motivational_labels)} | {lbl.lower(): i for i, lbl in enumerate(self.motivational_labels)},
            "irony": {lbl: i for i, lbl in enumerate(self.irony_labels)} | {lbl.lower(): i for i, lbl in enumerate(self.irony_labels)},
            "overall_sentiment": {lbl: i for i, lbl in enumerate(self.sentiment_labels)} | {lbl.lower(): i for i, lbl in enumerate(self.sentiment_labels)},
            "emotion": {lbl: i for i, lbl in enumerate(self.emotion_labels)} | {lbl.lower(): i for i, lbl in enumerate(self.emotion_labels)},
        }

    # ID to Label mappings
    @property
    def id_mappings(self) -> Dict[str, Dict[int, str]]:
        return {
            "humour": {i: lbl for i, lbl in enumerate(self.humour_labels)},
            "sarcasm": {i: lbl for i, lbl in enumerate(self.sarcasm_labels)},
            "offensive": {i: lbl for i, lbl in enumerate(self.offensive_labels)},
            "motivational": {i: lbl for i, lbl in enumerate(self.motivational_labels)},
            "irony": {i: lbl for i, lbl in enumerate(self.irony_labels)},
            "overall_sentiment": {i: lbl for i, lbl in enumerate(self.sentiment_labels)},
            "emotion": {i: lbl for i, lbl in enumerate(self.emotion_labels)},
        }

    @property
    def best_checkpoint_path(self) -> Path:
        return self.checkpoints_dir / "best_model.pth"

    @property
    def label_mappings_path(self) -> Path:
        return self.checkpoints_dir / "label_mappings.json"

    def save_label_mappings(self):
        with open(self.label_mappings_path, "w", encoding="utf-8") as f:
            json.dump(self.label_mappings, f, indent=2)
        print(f"[*] Saved label mappings to {self.label_mappings_path}")

    def to_dict(self) -> Dict[str, Any]:
        res = {}
        for k, v in self.__dict__.items():
            if isinstance(v, Path):
                res[k] = str(v)
            else:
                res[k] = v
        return res


default_config = Config()
