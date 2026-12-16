"""
FastAPI REST Service Module (5-Task Architecture)
Exposes:
- GET /health: Status & device
- POST /predict: Accepts meme image via multipart/form-data, returns 5-task predictions & XAI outputs.
"""

import shutil
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from utils.config import default_config
from inference.predict import MalayalamMemePredictor

app = FastAPI(
    title="5-Task Explainable Malayalam Meme Classifier API",
    description="Multimodal Multi-Task Classifier for Humour, Sarcasm, Offensive, Motivational, and Sentiment with LIME, SHAP, and Grad-CAM",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_predictor: Optional[MalayalamMemePredictor] = None

UPLOAD_DIR = default_config.project_root / "temp_uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/results", StaticFiles(directory=str(default_config.results_dir)), name="results")


def get_predictor() -> MalayalamMemePredictor:
    global _predictor
    if _predictor is None:
        print("[INFO] Initializing 5-Task MalayalamMemePredictor...")
        _predictor = MalayalamMemePredictor(config=default_config)
    return _predictor


@app.on_event("startup")
def startup_event():
    get_predictor()
    print("[INFO] API Ready.")


@app.get("/health")
def health_check():
    p = get_predictor()
    return {
        "status": "ok",
        "service": "5-Task Explainable Malayalam Meme Classifier",
        "tasks": ["humour", "sarcasm", "offensive", "motivational", "overall_sentiment"],
        "device": str(p.device),
    }


@app.post("/predict")
async def predict_meme(
    file: UploadFile = File(...),
    text_corrected: Optional[str] = Form(None),
    text_ocr: Optional[str] = Form(None),
    explain_task: str = Form("humour"),
    generate_explanations: bool = Form(True),
):
    """
    Returns exact JSON schema required with all 5 task predictions, OCR, and XAI.
    """
    p = get_predictor()

    valid_extensions = [".jpg", ".jpeg", ".png", ".webp"]
    file_ext = Path(file.filename).suffix.lower()
    if file_ext not in valid_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format '{file_ext}'. Allowed: {valid_extensions}",
        )

    temp_file = UPLOAD_DIR / f"upload_{file.filename}"
    try:
        with open(temp_file, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        result = p.predict(
            image_path=temp_file,
            text_corrected=text_corrected,
            text_ocr=text_ocr,
            explain_task=explain_task,
            generate_explanations=generate_explanations,
        )

        return result

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")
