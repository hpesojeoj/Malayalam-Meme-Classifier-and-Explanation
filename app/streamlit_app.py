"""
Streamlit Web Application for 5-Task Malayalam Meme Classification
Provides an academic UI displaying:
- Original Meme image
- Original OCR Text and Corrected Text
- 5-row prediction table with category and confidence score
- Interactive explainability tabs (LIME, SHAP, Grad-CAM) with task selection dropdown
"""

import os
import sys
from pathlib import Path
from PIL import Image
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.config import default_config
from inference.predict import MalayalamMemePredictor

st.set_page_config(
    page_title="5-Task Explainable Malayalam Meme Classifier",
    page_icon="🎭",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 800;
        color: #1E3A8A;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1.05rem;
        color: #4B5563;
        margin-bottom: 1.5rem;
    }
    .text-card {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 1rem;
        margin-bottom: 1rem;
    }
    .text-header {
        font-size: 0.85rem;
        font-weight: 700;
        color: #64748B;
        text-transform: uppercase;
        margin-bottom: 0.3rem;
    }
    .text-body {
        font-size: 1.1rem;
        color: #0F172A;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_predictor():
    return MalayalamMemePredictor(config=default_config)


def find_ground_truth(img_name: str):
    """Retrieves ground truth annotations from annotations_dataset.xlsx, testcases, or labels.csv."""
    if default_config.annotations_xlsx.exists():
        try:
            df = pd.read_excel(default_config.annotations_xlsx)
            m = df[df["Image_Filename"] == img_name]
            if not m.empty:
                r = m.iloc[0]
                return {
                    "ocr": str(r.get("Meme_Text_Original", "")),
                    "corr": str(r.get("English Translation of Meme_Text", "")),
                    "humour": str(r.get("Humour", "N/A")),
                    "sarcasm": str(r.get("Sarcasm", "N/A")),
                    "offensive": str(r.get("Offensive", "N/A")),
                    "irony": str(r.get("Irony", "N/A")),
                    "emotion": str(r.get("Emotion (Happy/Sad/Angry/Fear/Surprise/Neutral)", "N/A")),
                    "explanation": str(r.get("Explanation", "")),
                }
        except Exception:
            pass

    if default_config.testcases_xlsx.exists():
        try:
            df = pd.read_excel(default_config.testcases_xlsx)
            m = df[df["Image_Filename"] == img_name]
            if not m.empty:
                r = m.iloc[0]
                return {
                    "ocr": str(r.get("Meme_Text_Original", "")),
                    "corr": str(r.get("English Translation of Meme_Text", "")),
                    "humour": str(r.get("Humour", "N/A")),
                    "sarcasm": str(r.get("Sarcasm", "N/A")),
                    "offensive": str(r.get("Offensive", "N/A")),
                    "irony": str(r.get("Irony", "N/A")),
                    "emotion": str(r.get("Emotion (Happy/Sad/Angry/Fear/Surprise/Neutral)", "N/A")),
                    "explanation": str(r.get("Explanation", "")),
                }
        except Exception:
            pass

    if default_config.labels_csv.exists():
        try:
            df = pd.read_csv(default_config.labels_csv)
            m = df[df["image_name"] == img_name]
            if not m.empty:
                r = m.iloc[0]
                return {
                    "ocr": str(r.get("text_ocr", "")),
                    "corr": str(r.get("text_corrected", "")),
                    "humour": str(r.get("humour", "N/A")),
                    "sarcasm": str(r.get("sarcasm", "N/A")),
                    "offensive": str(r.get("offensive", "N/A")),
                    "irony": str(r.get("motivational", "N/A")),
                    "emotion": str(r.get("overall_sentiment", "N/A")),
                    "explanation": "",
                }
        except Exception:
            pass
    return None


def main():
    st.markdown('<div class="main-title">Explainable 5-Task Multimodal Meme Classifier</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">BTech S7 CSE Capstone: Humour, Sarcasm, Irony, Emotion, and Offensive Classification with LIME, SHAP, and Grad-CAM</div>', unsafe_allow_html=True)

    # Sidebar
    st.sidebar.title("Model & Dataset Info")
    st.sidebar.markdown("**Architecture:** Multimodal ViT + MuRIL")
    st.sidebar.markdown(f"**Vision Backbone:** `{default_config.vision_model_name}`")
    st.sidebar.markdown(f"**Text Backbone:** `{default_config.text_model_name}`")
    st.sidebar.markdown("**Primary Dataset:** 3,000 annotated memes (2,040 train / 510 val / 450 test)")
    st.sidebar.markdown("---")
    st.sidebar.subheader("5 Annotation Tasks")
    st.sidebar.markdown("- **Humour** (`No`, `Yes`)")
    st.sidebar.markdown("- **Sarcasm** (`No`, `Yes`)")
    st.sidebar.markdown("- **Offensive** (`No`, `Yes`)")
    st.sidebar.markdown("- **Irony / Motivational** (`No`, `Yes`)")
    st.sidebar.markdown("- **Emotion / Sentiment** (6 classes)")

    # Add a dedicated Expander Guide in the sidebar
    with st.sidebar.expander("📖 How to Train & Run (Quick Guide)", expanded=False):
        st.markdown("""
        **1. Train Model (CLI):**
        ```bash
        python train_model.py --epochs 25 --batch_size 16
        ```
        **2. Single Inference via CLI:**
        ```bash
        python run_inference.py --image "data/memes_dataset_400/bdd (1).png"
        ```
        **3. Start FastAPI Backend:**
        ```bash
        uvicorn api.main:app --port 8000 --reload
        ```
        **4. Start Streamlit App:**
        ```bash
        streamlit run app/streamlit_app.py
        ```
        *See `TRAIN_AND_RUN.md` for complete details.*
        """)

    with st.spinner("Loading Multimodal Models..."):
        predictor = get_predictor()

    col_left, col_right = st.columns([1, 1.3])

    with col_left:
        st.subheader("1. Select or Upload Meme")
        uploaded_file = st.file_uploader(
            "Upload Meme Image (JPG, PNG, WEBP)",
            type=["jpg", "jpeg", "png", "webp"],
        )

        sample_images = []
        if default_config.memes_400_dir.exists():
            sample_images += sorted(list(default_config.memes_400_dir.glob("*.png")) + list(default_config.memes_400_dir.glob("*.jpg")))
        if default_config.test_cases_dir.exists():
            sample_images += sorted(list(default_config.test_cases_dir.glob("*.png")) + list(default_config.test_cases_dir.glob("*.jpg")))
        if default_config.images_dir.exists() and not sample_images:
            sample_images += list(default_config.images_dir.glob("*.jpg"))[:100]

        selected_sample = None
        if sample_images:
            sample_names = ["-- Select from Dataset (first 150 of 3,000 memes) --"] + [f"{p.parent.name}/{p.name}" for p in sample_images[:150]]
            choice = st.selectbox("Choose sample meme:", sample_names)
            if choice != "-- Select from Dataset (first 150 of 3,000 memes) --":
                dir_name, file_name = choice.split("/", 1)
                selected_sample = default_config.data_dir / dir_name / file_name

        active_img_path = None
        if uploaded_file is not None:
            temp_path = default_config.project_root / "temp_uploads" / uploaded_file.name
            temp_path.parent.mkdir(parents=True, exist_ok=True)
            with open(temp_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            active_img_path = temp_path
        elif selected_sample is not None:
            active_img_path = selected_sample

        gt_info = None
        if active_img_path:
            img = Image.open(active_img_path)
            st.image(img, caption=active_img_path.name, use_container_width=True)

            gt_info = find_ground_truth(active_img_path.name)
            preset_ocr = gt_info.get("ocr", "") if gt_info else ""
            preset_corr = gt_info.get("corr", "") if gt_info else ""

            input_corr = st.text_area("Corrected / English Text (Model Input):", value=preset_corr)
            input_ocr = st.text_area("Original Meme / OCR Text:", value=preset_ocr)

            explain_task_choice = st.selectbox(
                "Select task to explain with XAI:",
                ["humour", "sarcasm", "offensive", "motivational", "overall_sentiment"],
                format_func=lambda x: "Irony" if x == "motivational" else ("Emotion" if x == "overall_sentiment" else x.replace("_", " ").title()),
            )
            explain_toggle = st.checkbox(
                "Generate visual XAI explanations (Grad-CAM, LIME, SHAP)",
                value=True,
                help="Computes visual heatmaps and text token attributions. Uncheck for instant 0.1s classification."
            )

            run_btn = st.button("Classify & Explain Meme", type="primary", use_container_width=True)
        else:
            st.info("Upload a meme image or pick one from the dataset dropdown.")
            run_btn = False

    with col_right:
        if active_img_path and run_btn:
            with st.status("Executing 5-Task Multimodal Classification...", expanded=True) as status:
                st.write("🔄 Extracting image features with ViT & tokenizing Malayalam text with MuRIL...")
                result = predictor.predict(
                    image_path=active_img_path,
                    text_corrected=input_corr if input_corr.strip() else None,
                    text_ocr=input_ocr if input_ocr.strip() else None,
                    explain_task=explain_task_choice,
                    generate_explanations=explain_toggle,
                )
                if explain_toggle:
                    st.write(f"📊 Generated Grad-CAM saliency, LIME token weights, and SHAP Shapley values for '{explain_task_choice}'...")
                status.update(label="✅ Classification Complete!", state="complete", expanded=False)

            st.subheader("2. Text Content")
            t1, t2 = st.columns(2)
            with t1:
                st.markdown(f"""
                <div class="text-card">
                    <div class="text-header">Original Meme / OCR Text</div>
                    <div class="text-body">{result['text_ocr'] if result['text_ocr'] else '<i>(None)</i>'}</div>
                </div>
                """, unsafe_allow_html=True)
            with t2:
                st.markdown(f"""
                <div class="text-card" style="border-left: 4px solid #3B82F6;">
                    <div class="text-header">English / Corrected Text</div>
                    <div class="text-body">{result['text_corrected'] if result['text_corrected'] else '<i>(None)</i>'}</div>
                </div>
                """, unsafe_allow_html=True)

            st.subheader("3. 5-Task Classification Predictions")
            pred_data = [
                {"Annotation Task": "Humour", "Prediction": result["humour"]["label"], "Confidence": f"{result['humour']['confidence']*100:.1f}%"},
                {"Annotation Task": "Sarcasm", "Prediction": result["sarcasm"]["label"], "Confidence": f"{result['sarcasm']['confidence']*100:.1f}%"},
                {"Annotation Task": "Offensive", "Prediction": result["offensive"]["label"], "Confidence": f"{result['offensive']['confidence']*100:.1f}%"},
                {"Annotation Task": "Irony / Motivational", "Prediction": result["motivational"]["label"], "Confidence": f"{result['motivational']['confidence']*100:.1f}%"},
                {"Annotation Task": "Emotion / Sentiment", "Prediction": result["overall_sentiment"]["label"], "Confidence": f"{result['overall_sentiment']['confidence']*100:.1f}%"},
            ]
            if gt_info:
                for row_d in pred_data:
                    task_k = row_d["Annotation Task"].split()[0].lower()
                    gt_v = gt_info.get(task_k, "N/A")
                    row_d["Ground Truth"] = gt_v
            st.table(pd.DataFrame(pred_data))

            st.markdown("---")
            st.subheader(f"4. Explainable AI (XAI) for: {explain_task_choice.replace('_', ' ').title()}")

            tabs = st.tabs(["Grad-CAM Saliency", "LIME Token Attribution", "SHAP Feature Values", "Synthesized Summary"])

            with tabs[0]:
                st.markdown(f"#### Grad-CAM Heatmap for {explain_task_choice.replace('_', ' ').title()}")
                g1, g2 = st.columns(2)
                with g1:
                    st.image(active_img_path, caption="Original Meme", use_container_width=True)
                with g2:
                    if result.get("gradcam_path") and Path(result["gradcam_path"]).exists():
                        st.image(result["gradcam_path"], caption=f"Grad-CAM Heatmap ({result[explain_task_choice]['label']})", use_container_width=True)
                    else:
                        st.info("Grad-CAM visualization was not generated. Enable the XAI toggle and re-run.")

            with tabs[1]:
                st.markdown(f"#### LIME Word Contributions for {explain_task_choice.replace('_', ' ').title()}")
                if result.get("lime_chart_path") and Path(result["lime_chart_path"]).exists():
                    st.image(result["lime_chart_path"], caption="LIME Token Attribution Chart", use_container_width=True)
                if result.get("lime_explanation"):
                    st.dataframe(pd.DataFrame(result["lime_explanation"], columns=["Token", "Contribution Weight"]), use_container_width=True)
                elif not result.get("lime_chart_path"):
                    st.info("LIME explanation was not generated. Enable the XAI toggle and re-run.")

            with tabs[2]:
                st.markdown(f"#### SHAP Values for {explain_task_choice.replace('_', ' ').title()}")
                if result.get("shap_chart_path") and Path(result["shap_chart_path"]).exists():
                    st.image(result["shap_chart_path"], caption="SHAP Value Chart", use_container_width=True)
                if result.get("shap_explanation"):
                    st.dataframe(pd.DataFrame(result["shap_explanation"], columns=["Token / Feature", "Shapley Value"]), use_container_width=True)
                elif not result.get("shap_chart_path"):
                    st.info("SHAP values were not generated. Enable the XAI toggle and re-run.")

            with tabs[3]:
                st.markdown("#### Multimodal Decision Summary")
                st.info(result.get("summary", ""))
                st.caption(result.get("disclaimer", ""))


if __name__ == "__main__":
    main()
