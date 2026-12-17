# Explainable 5-Task Multimodal Meme Classification of Malayalam Memes

An Academic BTech S7 CSE Capstone Research Project implementing a 5-task multimodal deep learning architecture with triple explainability (LIME, SHAP, and Grad-CAM) for social media meme understanding.

---

## 1. Project Title
**Explainable 5-Task Multimodal Meme Classification of Malayalam Memes**

## 2. Abstract
Internet memes convey complex humor, sarcasm, emotional subtext, and hostility through intricate synergy between visual elements and text. This research project presents a multimodal multi-task deep learning framework that couples a **Vision Transformer (ViT)** with **Google MuRIL** (Multilingual Representations for Indian Languages). The model simultaneously classifies five ground-truth annotation dimensions:
1. **Humour** (`Yes`, `No`)
2. **Sarcasm** (`Yes`, `No`)
3. **Offensive Content** (`Yes`, `No`)
4. **Irony** (`Yes`, `No`)
5. **Emotion** (`Happy`, `Neutral`, `Angry`, `Sad`, `Surprise`, `Fear`)

To ensure transparency, the system implements **triple explainability (XAI)**: **LIME** for token perturbation, **SHAP** for game-theoretic feature attribution, and **Grad-CAM** for visual attention saliency mapping.

## 3. Dataset Format & Schema
The supplied dataset contains **3,000 annotated memes** (2,147 Malayalam, 693 Manglish, 156 English, 4 Tamil). Annotations are in `data/memes_dataset_400/memes_dataset_400/annotations_dataset.xlsx`, and the corresponding images are in the same folder. (The folder name is historical; it holds all 3,000 memes.)

`train_model.py` holds out a seeded 15% test split and divides the rest 80/20 into training and validation:

| Split | Memes |
| :--- | ---: |
| Train | 2,040 |
| Validation | 510 |
| Test | 450 |
| **Total** | **3,000** |

| Column | Description | Example |
| :--- | :--- | :--- |
| `Image_Filename` | Meme image filename | `memes (1).gif` |
| `Meme_Text_Original` | Text transcribed from the meme | Malayalam, English, or Manglish text |
| `Humour` | Humour annotation | `Yes` / `No` |
| `Sarcasm` | Sarcasm annotation | `Yes` / `No` |
| `Offensive` | Offensive content annotation | `Yes` / `No` |
| `Irony` | Irony annotation (used by the model's motivational head) | `Yes` / `No` |
| `Emotion (Happy/Sad/Angry/Fear/Surprise/Neutral)` | Emotion annotation (used by the model's sentiment head) | `Happy`, `Sad`, `Angry`, `Fear`, `Surprise`, `Neutral` |
| `Explanation` | Short human explanation of the meme (all 3,000 rows; used to train the T5 explanation generator) | `Commerce-student pun. Harmless.` |

The workbook also includes the language and an English translation for each meme. Training uses the five annotated targets above. 22 memes are labelled `Disgust`, which is not one of the six emotion classes, so their emotion label is ignored during training. The model code names the `Irony` and `Emotion` outputs `motivational` and `overall_sentiment`, respectively.

## 4. Multimodal Architecture
```
                         MEME IMAGE & TEXT_CORRECTED
                                      |
                +---------------------+---------------------+
                |                                           |
                v                                           v
       IMAGE PREPROCESSING                           PREPROCESSED TEXT
      (224x224, Normalized)                         (Meme_Text_Original)
                |                                           |
                v                                           v
       VISION TRANSFORMER (ViT)                        Google MuRIL
                |                                           |
                v                                           v
         IMAGE EMBEDDING                             TEXT EMBEDDING
            (768 dim)                                  (768 dim)
                |                                           |
                +---------------------+---------------------+
                                      |
                                      v
                           MULTIMODAL FEATURE FUSION
                              [concat(text, image)]
                                      |
                                      v
                                  FUSION MLP
                      (Linear -> LayerNorm -> GELU -> Dropout)
                                      |
                                      v
                         SHARED MULTIMODAL EMBEDDING
                                      |
       +------------+-----------+-----+-----------+------------+
       |            |           |                 |            |
       v            v           v                 v            v
  HUMOUR HEAD  SARCASM HEAD OFFENSIVE HEAD  IRONY HEAD       EMOTION HEAD
   (2 classes)  (2 classes) (2 classes)     (2 classes)     (6 classes)
       |            |           |                 |            |
       +------------+-----------+-----+-----------+------------+
                                      |
                                      v
                            MASKED MULTI-TASK LOSS
           (Weighted sum of 5 CrossEntropyLosses with ignore_index=-100)
                                      |
                     +----------------+----------------+
                     |                |                |
                     v                v                v
                  GRAD-CAM          LIME             SHAP
               (Visual Saliency) (Word Attrib)   (Shapley Attrib)
                                      |
                                      v
                            5-TASK INTERACTIVE UI
```

## 5. Multi-Task Objective
$$\mathcal{L}_{total} = w_h \mathcal{L}_{CE}^{humour} + w_s \mathcal{L}_{CE}^{sarcasm} + w_o \mathcal{L}_{CE}^{offensive} + w_m \mathcal{L}_{CE}^{motivational} + w_{sent} \mathcal{L}_{CE}^{sentiment}$$

All loss terms utilize `ignore_index=-100` to handle missing annotations transparently.

## 6. How to Run

### Step 1: Install Requirements
```bash
pip install -r requirements.txt
```

### Step 2: Train Multimodal Model, Baselines & Explainer
```bash
python train_model.py --epochs 25 --batch_size 16 --lr 0.001
```
Runs the dataset analysis (charts in `results/dataset_analysis/`), trains the text-only, image-only and multimodal models, fine-tunes the T5 explanation generator, and evaluates explainability.

### Step 3 (optional): Retrain / Re-evaluate Only the Explainer
```bash
python train_explainer.py            # retrain T5 explainer + evaluate, reusing checkpoints/best_model.pth
python train_explainer.py --resume   # continue a paused explainer run
python train_explainer.py --skip_training   # evaluate the current explainer only
```

### Step 3b (optional): Benchmark / Re-tune OCR
```bash
python evaluate_ocr.py            # cache Surya output, tune filters on training memes, report on the 450 test memes
python evaluate_ocr.py --no_tune  # re-score the current utils/config.py OCR settings
```
Writes `results/ocr_evaluation.json`. Current result on the test memes: character error rate 0.293 → 0.224, word error rate 0.497 → 0.414 after filtering out watermark-style text.

### Step 3c (optional): Explainability & Error Analysis Report
```bash
python s7_analysis.py                # about 1 hour on a 4 GB GPU
python s7_analysis.py --skip_images  # words, languages and errors only
```
Writes `results/s7/`:
- top-10 words per emotion (Integrated Gradients, overall and per language)
- a Malayalam vs Manglish comparison
- an exact image-vs-text Shapley split of every test prediction
- image LIME, SHAP and Grad-CAM figures over superpixels, with a region deletion test
- `error_analysis.xlsx`: every misclassified test meme, with automatic error categories and a column to tag by hand
- `S7_REPORT.md`: a summary of the tables

### Step 4: Run Meme Inference in Terminal
```bash
# Recommended: Formatted terminal CLI table
python run_inference.py --image "data/memes_dataset_400/memes_dataset_400/meme_1802.jpg"

# Interactive terminal mode:
python run_inference.py --interactive

# Or Python one-liner:
python -c "from inference.predict import MalayalamMemePredictor; p = MalayalamMemePredictor(); res = p.predict('data/memes_dataset_400/memes_dataset_400/meme_1802.jpg'); print(res)"
```

### Step 5: Start FastAPI Backend
```bash
uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload
```
Swagger UI available at: `http://127.0.0.1:8000/docs`

### Step 6: Launch Streamlit Dashboard
```bash
streamlit run app/streamlit_app.py
```

---
*Created for BTech S7 CSE Capstone Research Project.*
