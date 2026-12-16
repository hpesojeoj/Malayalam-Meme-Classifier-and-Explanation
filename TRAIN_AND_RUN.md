# Step-by-Step Guide: How to Train and Run the Model

This guide explains how to set up, train, evaluate, and deploy the **5-Task Explainable Multimodal Malayalam Meme Classifier** (Humour, Sarcasm, Offensive, Irony, and Emotion).

---

## Table of Contents
1. [Prerequisites & Environment Setup](#1-prerequisites--environment-setup)
2. [Dataset Overview](#2-dataset-overview)
3. [How to Train the Model](#3-how-to-train-the-model)
4. [How to Evaluate & Compare Baselines](#4-how-to-evaluate--compare-baselines)
5. [How to Run Single Meme Inference](#5-how-to-run-single-meme-inference)
6. [How to Run the FastAPI Backend](#6-how-to-run-the-fastapi-backend)
7. [How to Run the Streamlit Web Application](#7-how-to-run-the-streamlit-web-application)
8. [Understanding the XAI Explanations](#8-understanding-the-xai-explanations)
9. [Troubleshooting & FAQs](#9-troubleshooting--faqs)

---

## 1. Prerequisites & Environment Setup

### System Requirements
- **Operating System:** Windows, Linux, or macOS
- **Python:** Python 3.10 to 3.14
- **Hardware:** Works on CPU; automatically utilizes NVIDIA CUDA GPU if available.

### Setup Instructions
Open PowerShell or Command Prompt and navigate to the project directory:
```powershell
cd malayalam_meme_classifier
```

*(Optional but recommended)* Create and activate a virtual environment:
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

Install all required dependencies:
```powershell
pip install -r requirements.txt
```

---

## 2. Dataset Overview

The project uses a human-annotated dataset of **3,000 Malayalam memes** (2,147 Malayalam, 693 Manglish, 156 English, 4 Tamil):
- **Annotations:** `data/memes_dataset_400/memes_dataset_400/annotations_dataset.xlsx`
- **Images:** the same folder (`meme_1.jpg` ... plus `bdd (n).png`, `expr (n).jpg`, `memes (n).gif`, etc.)

The folder name `memes_dataset_400` is historical; it holds all 3,000 memes.

`train_model.py` holds out a seeded 15% test split, then divides the rest 80/20:

| Split | Memes |
| :--- | ---: |
| Train | 2,040 |
| Validation | 510 |
| Test | 450 |

The model trains across **five annotation dimensions simultaneously**:

| Task | Classes | Distribution (all 3,000) |
| :--- | :--- | :--- |
| **Humour** | `Yes`, `No` | 2,900 Yes / 100 No |
| **Sarcasm** | `Yes`, `No` | 2,398 Yes / 602 No |
| **Offensive** | `Yes`, `No` | 1,500 Yes / 1,500 No |
| **Irony** (code name `motivational`) | `Yes`, `No` | 2,197 Yes / 803 No |
| **Emotion** (code name `overall_sentiment`) | `Happy`, `Neutral`, `Angry`, `Sad`, `Surprise`, `Fear` | 1,269 / 175 / 708 / 361 / 317 / 148 |

22 memes are labelled `Disgust`, which is not one of the six emotion classes; their emotion label is ignored during training. Every meme also has a short human `Explanation`, used to train the T5 explanation generator.

The primary text input is `Meme_Text_Original` (falling back to `text_corrected` / `text_ocr` if empty).

---

## 3. How to Train the Model

The training script is [`train_model.py`](train_model.py).

### Full Training
```powershell
python train_model.py --epochs 25 --batch_size 16 --lr 1e-3
```

This single command runs the whole pipeline: dataset analysis, the **Text Only (MuRIL)** and **Image Only (ViT)** baselines, the **Multimodal** model, the T5 explanation generator, and the explainability evaluation.

### Training Parameters Explained:
- `--epochs 25`: Maximum epochs for the classification heads (default 25).
- `--batch_size 16`: Memes per batch (default 16). On CPU or a 4 GB GPU, use 4 or 8.
- `--lr 1e-3`: Learning rate for the classification heads (default 1e-3).

### Retrain Only the Explainer
To retrain and re-evaluate just the T5 explanation generator and the XAI metrics, reusing `checkpoints/best_model.pth`:
```powershell
python train_explainer.py                 # retrain + evaluate
python train_explainer.py --resume        # continue a paused run
python train_explainer.py --skip_training # evaluate the current explainer only
```

### Training Artifacts Generated:
- **Best Model Weights:** Saved to `checkpoints/best_model.pth`
- **Label Mappings:** Saved to `checkpoints/label_mappings.json`
- **Loss & Metric Curves:** Saved to `results/training_curves.png`
- **Training Logs:** Saved to `results/training_history.json`

---

## 4. How to Evaluate & Compare Baselines

`train_model.py` computes metrics across all five tasks on the 450-meme test split and saves a comparative ablation table.

### View the Comparative Table
```powershell
python -c "import pandas as pd; print(pd.read_csv('results/baseline_comparison.csv'))"
```

Example Output:
```text
                           Model Humour Acc Humour F1 Sarcasm Acc Sarcasm F1 Irony Acc Irony F1 Emotion Acc Emotion F1 Offensive Acc Offensive F1
               Text Only (MuRIL)     96.67%    0.4915      75.78%     0.4311    71.56%   0.4171      42.12%     0.0988        71.56%       0.7120
                Image Only (ViT)     96.44%    0.6832      82.67%     0.7245    81.11%   0.7579      39.41%     0.1891        65.33%       0.6533
Multimodal (Proposed ViT+MuRIL)     96.00%    0.6147      80.44%     0.7042    78.67%   0.7243      36.49%     0.2044        63.78%       0.6367
```

### View Confusion Matrices
High-resolution confusion matrices are automatically saved to `results/`:
- `results/multimodal_humour_cm.png`
- `results/multimodal_sarcasm_cm.png`
- `results/multimodal_offensive_cm.png`
- `results/multimodal_motivational_cm.png`
- `results/multimodal_overall_sentiment_cm.png`

---

## 5. How to Run Single Meme Inference

To classify an individual meme from the terminal:

```powershell
# 1. Quick run on the first meme in the dataset folder
python run_inference.py

# 2. Run on any specific meme image:
python run_inference.py --image "data/memes_dataset_400/memes_dataset_400/meme_1802.jpg"

# 3. Interactive terminal mode (classify multiple memes sequentially):
python run_inference.py --interactive

# 4. Generate visual XAI explanations (Grad-CAM, LIME, SHAP):
python run_inference.py --image "data/memes_dataset_400/memes_dataset_400/meme_1802.jpg" --explain --task humour

# 5. One-liner directly via Python:
python -c "from inference.predict import MalayalamMemePredictor; p = MalayalamMemePredictor(); res = p.predict('data/memes_dataset_400/memes_dataset_400/meme_1802.jpg', explain_task='humour'); print(res)"
```

Or write a simple Python script:
```python
from inference.predict import MalayalamMemePredictor

# 1. Initialize predictor (loads checkpoints/best_model.pth automatically)
predictor = MalayalamMemePredictor()

# 2. Predict meme image
result = predictor.predict(
    image_path="data/memes_dataset_400/memes_dataset_400/meme_1802.jpg",
    explain_task="humour",      # Task to explain: humour, sarcasm, offensive, motivational (irony), or overall_sentiment (emotion)
    generate_explanations=True  # Generates LIME, SHAP, and Grad-CAM
)

# 3. Print 5-Task predictions
print(f"Humour:       {result['humour']['label']} ({result['humour']['confidence']*100:.1f}%)")
print(f"Sarcasm:      {result['sarcasm']['label']} ({result['sarcasm']['confidence']*100:.1f}%)")
print(f"Offensive:    {result['offensive']['label']} ({result['offensive']['confidence']*100:.1f}%)")
print(f"Irony:        {result['motivational']['label']} ({result['motivational']['confidence']*100:.1f}%)")
print(f"Emotion:      {result['overall_sentiment']['label']} ({result['overall_sentiment']['confidence']*100:.1f}%)")

print("\nGrad-CAM Heatmap Path:", result['gradcam_path'])
print("\nSynthesized Summary:\n", result['summary'])
```

---

## 6. How to Run the FastAPI Backend

The project includes a production REST API built with **FastAPI**.

### Start the Server:
```powershell
uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload
```

- **API Base URL:** `http://127.0.0.1:8000`
- **Interactive Swagger Documentation:** [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- **Health Check:** [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)

### Test the `/predict` Endpoint via cURL:
```powershell
curl -X POST "http://127.0.0.1:8000/predict" `
     -F "file=@data/memes_dataset_400/memes_dataset_400/meme_1802.jpg" `
     -F "explain_task=humour"
```

### JSON Response Example:
```json
{
  "image_name": "meme_1802.jpg",
  "text_ocr": "ഫ്ലൈറ്റിൽ ECONOMY ക്ലാസ്സ് വേണോ അതോ BUSINESS ക്ലാസ്സ് വേണോ...",
  "text_corrected": "ഫ്ലൈറ്റിൽ ECONOMY ക്ലാസ്സ് വേണോ അതോ BUSINESS ക്ലാസ്സ് വേണോ...",
  "humour": {
    "label": "Yes",
    "confidence": 0.9712,
    "index": 1
  },
  "sarcasm": {
    "label": "Yes",
    "confidence": 0.8123,
    "index": 1
  },
  "offensive": {
    "label": "No",
    "confidence": 0.6841,
    "index": 0
  },
  "motivational": {
    "label": "Yes",
    "confidence": 0.7420,
    "index": 1
  },
  "overall_sentiment": {
    "label": "Happy",
    "confidence": 0.5310,
    "index": 0
  },
  "gradcam_path": ".../gradcam_humour_Yes.png",
  "summary": "The multimodal model classified the meme as follows: ...",
  "disclaimer": "Academic Disclaimer: LIME, SHAP, and Grad-CAM provide feature attribution..."
}
```

---

## 7. How to Run the Streamlit Web Application

The interactive web dashboard allows users to upload memes or select from the 3,000-meme dataset, view original OCR and corrected text, inspect 5-task prediction meters, and interact with the XAI tabs.

### Start Streamlit:
```powershell
streamlit run app/streamlit_app.py
```

It will automatically open your web browser at:
🌐 **`http://localhost:8501`**

### Features Available in the UI:
1. **Meme Selection:** Upload any custom image or pick from the dataset dropdown (the first 150 of the 3,000 memes are listed).
2. **Text Inspector:** Displays both Original OCR Text and Corrected Text side-by-side.
3. **5-Task Results Table:** Instant confidence percentages for Humour, Sarcasm, Offensive, Irony, and Emotion.
4. **Task Selector for XAI:** Select which task you want explained from a dropdown.
5. **Interactive Tabs:**
   - **Grad-CAM Saliency:** Side-by-side view of the original meme and the thermal attention heatmap.
   - **LIME Word Attributions:** Horizontal bar chart displaying words contributing to vs. opposing the prediction.
   - **SHAP Values:** Game-theoretic Shapley value breakdown.
   - **Synthesized Summary:** Formal natural language multimodal explanation with academic disclaimers.

---

## 8. Understanding the XAI Explanations

The system provides **three complementary explainability perspectives**:

1. **Grad-CAM (Visual Localization):**
   - **What it shows:** Highlights the spatial regions in the meme (e.g. facial expression, background object, or gesture) that activated the Vision Transformer.
   - **How to read:** Red/Yellow areas indicate high model attention; Blue/Cool areas indicate low influence.

2. **LIME (Local Word Importance):**
   - **What it shows:** A surrogate linear model fitted on `lime_num_samples` (default 500) word-perturbed copies of the text while holding the image constant.
   - **How to read:** Green bars show words that positively drove the classification (e.g., `"CHALLENGE"`, `"FRIEND"`); Red bars show words that opposed it.

3. **SHAP (Game-Theoretic Shapley Values):**
   - **What it shows:** Estimates each word's Shapley value (its average marginal contribution across word orderings) by sampling random permutations, up to `shap_max_evals` model evaluations (default 1,000, set in `utils/config.py`).
   - **How to read:** Positive values indicate features that pushed the score toward the target class relative to an empty baseline.

---

## 9. Troubleshooting & FAQs

### Q: Why does the model train on CPU when I run it?
If you do not have an NVIDIA GPU with CUDA installed, PyTorch automatically defaults to CPU mode. The code is written with automatic device detection (`device = 'cuda' if torch.cuda.is_available() else 'cpu'`), so no manual code changes are required.

### Q: How do I change the number of epochs or batch size?
You can adjust them via command line:
```powershell
python train_model.py --epochs 20 --batch_size 16
```
Or edit the defaults directly in [`utils/config.py`](utils/config.py).

### Q: Can this model classify Malayalam script and English memes?
**Yes.** Google MuRIL natively supports Malayalam script (`\u0D00-\u0D7F`), English WordPieces, and code-mixed transliteration (Manglish). The Vision Transformer is language-agnostic.

---
*BTech S7 CSE Capstone Project Guide.*
