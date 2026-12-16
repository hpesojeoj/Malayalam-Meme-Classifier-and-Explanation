"""
Combined Multimodal 5-Task Explanation Synthesizer
Synthesizes predictions across Humour, Sarcasm, Offensive, Motivational, and Overall Sentiment.
"""

from typing import Dict, Any, List


def generate_combined_explanation(
    text_ocr: str,
    text_corrected: str,
    predictions: Dict[str, Dict[str, Any]],
    explained_task: str,
    lime_attributions: List[tuple],
    shap_attributions: List[tuple],
    gradcam_path: str,
) -> Dict[str, Any]:
    """
    Synthesizes multi-task predictions into a structured natural-language summary.
    """
    pred_summary = (
        f"Humour: {predictions['humour']['label'].upper()} ({predictions['humour']['confidence']*100:.1f}%), "
        f"Sarcasm: {predictions['sarcasm']['label'].upper()} ({predictions['sarcasm']['confidence']*100:.1f}%), "
        f"Offensive: {predictions['offensive']['label'].upper()} ({predictions['offensive']['confidence']*100:.1f}%), "
        f"Motivational: {predictions['motivational']['label'].upper()} ({predictions['motivational']['confidence']*100:.1f}%), "
        f"Overall Sentiment: {predictions['overall_sentiment']['label'].upper()} ({predictions['overall_sentiment']['confidence']*100:.1f}%)."
    )

    top_lime = [t[0] for t in lime_attributions if t[1] > 0][:3]
    text_to_show = text_corrected if text_corrected else text_ocr

    xai_desc = (
        f"For the task '{explained_task.replace('_', ' ').title()}', the primary text features "
        f"({top_lime or ['tokens']}) contributed significantly toward the selected classification. "
        f"Grad-CAM visual attribution indicates the salient image regions that influenced the visual encoder."
    )

    summary = f"The multimodal model classified the meme as follows: {pred_summary} {xai_desc}"

    return {
        "text_ocr": text_ocr,
        "text_corrected": text_corrected,
        "predictions": predictions,
        "explained_task": explained_task,
        "summary": summary,
        "disclaimer": (
            "Academic Disclaimer: LIME, SHAP, and Grad-CAM provide feature attribution and sensitivity mappings. "
            "They do not establish definitive real-world causality."
        ),
        "gradcam_path": gradcam_path,
        "lime_attributions": lime_attributions[:5],
        "shap_attributions": shap_attributions[:5],
    }
