"""
Streamlit dashboard for the Explainable 5-Task Malayalam Meme Classifier.

Pick a meme from the 3,000-meme dataset (or upload one), run the multimodal
ViT + MuRIL model, and inspect:
- predictions for Humour, Sarcasm, Offensive, Irony and Emotion with confidence,
  checked against the human labels when the meme is from the dataset
- why: Grad-CAM image focus, LIME and SHAP word importance

Run:  streamlit run app/streamlit_app.py
"""

import html
import json
import random
import re
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.config import default_config
from inference.predict import MalayalamMemePredictor

st.set_page_config(
    page_title="Malayalam Meme Classifier",
    page_icon="🎭",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ----------------------------------------------------------------------
# Design tokens (light theme, see .streamlit/config.toml)
# ----------------------------------------------------------------------
ACCENT = "#257de0"        # primary / sequential blue
SUPPORT = "#257de0"       # diverging pole: supports the prediction
OPPOSE = "#ec4647"        # diverging pole: opposes the prediction
GOOD = "#0aac23"          # status: matches human label
CRITICAL = "#dc3c3d"      # status: differs from human label
TEXT = "#191919"
TEXT_2 = "#5f6368"
GRID = "#eef0f3"

TASKS = [
    # (result key, display name, ground-truth key, short description)
    ("humour", "Humour", "humour", "Is it meant to be funny?"),
    ("sarcasm", "Sarcasm", "sarcasm", "Says the opposite of what it means?"),
    ("offensive", "Offensive", "offensive", "Insulting, abusive or crude?"),
    ("motivational", "Irony", "irony", "Outcome contrary to expectation?"),
    ("overall_sentiment", "Emotion", "emotion", "Dominant emotion conveyed"),
]
TASK_NAMES = {k: name for k, name, _, _ in TASKS}
NO_SAMPLE = "Choose a meme…"

st.markdown(
    f"""
<style>
  .block-container {{ padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1320px; }}
  [data-testid="stHeader"] {{ background: transparent; }}
  h1, h2, h3, h4 {{ letter-spacing: -0.01em; }}

  /* Header */
  .hero {{ display:flex; justify-content:space-between; align-items:flex-end; gap:1.5rem;
          flex-wrap:wrap; margin-bottom:1.4rem; }}
  .eyebrow {{ font-size:.78rem; font-weight:600; letter-spacing:.08em; text-transform:uppercase;
             color:{ACCENT}; margin-bottom:.35rem; }}
  .hero h1 {{ font-size:2.05rem; font-weight:750; color:{TEXT}; margin:0; padding:0; line-height:1.15; }}
  .hero p {{ color:{TEXT_2}; margin:.45rem 0 0; font-size:1rem; max-width:640px; }}
  .stats {{ display:flex; gap:.6rem; flex-wrap:wrap; }}
  .stat {{ background:#fff; border:1px solid #e3e6eb; border-radius:12px; padding:.55rem .9rem; min-width:104px; }}
  .stat b {{ display:block; font-size:1.15rem; color:{TEXT}; font-weight:700; }}
  .stat span {{ font-size:.76rem; color:{TEXT_2}; }}

  /* Cards: bordered st.container(key="card_…") */
  [class*="st-key-card_"] {{ background:#fff; border-radius:16px !important;
      box-shadow: 0 1px 2px rgba(16,24,40,.04), 0 1px 3px rgba(16,24,40,.06); }}
  .section-title {{ font-size:1.02rem; font-weight:700; color:{TEXT}; margin:0 0 .15rem; }}
  .section-sub {{ font-size:.85rem; color:{TEXT_2}; margin:0 0 .6rem; }}
  .step {{ display:inline-flex; align-items:center; justify-content:center; width:1.45rem; height:1.45rem;
          border-radius:50%; background:#eaf2fd; color:{ACCENT}; font-size:.78rem; font-weight:700;
          margin-right:.45rem; vertical-align:1px; }}

  /* Prediction tiles */
  .pred-grid {{ display:grid; grid-template-columns:repeat(4, minmax(0,1fr)); gap:.75rem; }}
  @media (max-width: 1100px) {{ .pred-grid {{ grid-template-columns:repeat(2, minmax(0,1fr)); }} }}
  .tile {{ border:1px solid #e3e6eb; border-radius:14px; padding:.85rem .95rem .8rem; background:#fff; }}
  .tile .name {{ font-size:.78rem; font-weight:600; color:{TEXT_2}; text-transform:uppercase; letter-spacing:.05em; }}
  .tile .label {{ font-size:1.45rem; font-weight:750; color:{TEXT}; margin:.15rem 0 .45rem; line-height:1.2; }}
  .tile .desc {{ font-size:.74rem; color:{TEXT_2}; margin-top:.5rem; }}
  .meter {{ height:6px; border-radius:6px; background:{GRID}; overflow:hidden; }}
  .meter > div {{ height:100%; border-radius:6px; background:{ACCENT}; }}
  .conf {{ display:flex; justify-content:space-between; font-size:.78rem; color:{TEXT_2}; margin-top:.3rem; }}
  .gt {{ display:inline-flex; align-items:center; gap:.3rem; font-size:.74rem; font-weight:600;
        margin-top:.55rem; padding:.12rem .5rem; border-radius:999px; }}
  .gt.ok {{ color:#067a19; background:#e8f7eb; }}
  .gt.bad {{ color:#b42324; background:#fdecec; }}
  .gt.na {{ color:{TEXT_2}; background:{GRID}; }}

  /* Emotion distribution */
  .emo {{ border:1px solid #e3e6eb; border-radius:14px; padding:.85rem .95rem; margin-top:.75rem; background:#fff; }}
  .emo-row {{ display:grid; grid-template-columns:78px 1fr 52px; align-items:center; gap:.6rem; margin:.28rem 0; }}
  .emo-row .k {{ font-size:.85rem; color:{TEXT}; }}
  .emo-row .v {{ font-size:.8rem; color:{TEXT_2}; text-align:right; font-variant-numeric:tabular-nums; }}
  .emo-bar {{ height:10px; background:{GRID}; border-radius:5px; overflow:hidden; }}
  .emo-bar > div {{ height:100%; border-radius:5px; background:#9dc8f7; }}
  .emo-bar > div.top {{ background:{ACCENT}; }}

  /* Text blocks */
  .meme-text {{ font-size:1.05rem; line-height:1.6; color:{TEXT}; background:#f8f9fb; border:1px solid #e3e6eb;
               border-radius:12px; padding:.75rem .9rem; }}
  .kv {{ font-size:.78rem; font-weight:600; color:{TEXT_2}; text-transform:uppercase; letter-spacing:.05em; margin:.9rem 0 .3rem; }}
  .muted {{ color:{TEXT_2}; font-size:.85rem; }}

  /* Empty state */
  .empty {{ text-align:center; padding:3.2rem 1.5rem; color:{TEXT_2}; }}
  .empty .big {{ font-size:2.4rem; margin-bottom:.4rem; }}
  .empty h3 {{ color:{TEXT}; font-size:1.15rem; margin:.2rem 0 .4rem; }}
  .empty ol {{ display:inline-block; text-align:left; margin:.6rem auto 0; font-size:.92rem; line-height:1.8; }}

  /* Sidebar model card */
  .mc-row {{ display:flex; justify-content:space-between; font-size:.85rem; padding:.28rem 0; border-bottom:1px solid {GRID}; }}
  .mc-row span:last-child {{ font-variant-numeric:tabular-nums; color:{TEXT}; font-weight:600; }}

  .st-key-card_input [data-testid="stImage"] img {{ max-height:360px; object-fit:contain; background:#f3f4f6; border-radius:10px; }}
  .stTabs [data-baseweb="tab-list"] {{ gap:.25rem; }}
  .stTabs [data-baseweb="tab"] {{ padding:.5rem .8rem; }}
</style>
""",
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------
# Data helpers (cached)
# ----------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_predictor():
    return MalayalamMemePredictor(config=default_config)


@st.cache_data(show_spinner=False)
def load_annotations() -> pd.DataFrame:
    if not default_config.annotations_xlsx.exists():
        return pd.DataFrame()
    df = pd.read_excel(default_config.annotations_xlsx)
    df["Image_Filename"] = df["Image_Filename"].astype(str).str.strip()
    return df


@st.cache_data(show_spinner=False)
def test_split_names() -> set:
    df = load_annotations()
    if df.empty:
        return set()
    return set(df.sample(frac=0.15, random_state=default_config.seed)["Image_Filename"])


def _natural_key(name: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


@st.cache_data(show_spinner=False)
def list_dataset_images() -> list:
    d = default_config.memes_400_dir
    if not d.exists():
        return []
    exts = {".png", ".jpg", ".jpeg", ".gif", ".webp"}
    return sorted((p.name for p in d.iterdir() if p.suffix.lower() in exts), key=_natural_key)


def ground_truth(img_name: str):
    df = load_annotations()
    if df.empty:
        return None
    m = df[df["Image_Filename"] == img_name]
    if m.empty:
        return None
    r = m.iloc[0]
    clean = lambda v: "" if pd.isna(v) else str(v).strip()
    return {
        "text": clean(r.get("Meme_Text_Original")),
        "translation": clean(r.get("English Translation of Meme_Text")),
        "language": clean(r.get("Language (Malayalam/English/Manglish)")),
        "explanation": clean(r.get("Explanation")),
        "humour": clean(r.get("Humour")),
        "sarcasm": clean(r.get("Sarcasm")),
        "offensive": clean(r.get("Offensive")),
        "irony": clean(r.get("Irony")),
        "emotion": clean(r.get("Emotion (Happy/Sad/Angry/Fear/Surprise/Neutral)")),
    }


@st.cache_data(show_spinner=False)
def model_card():
    card = {}
    csv = default_config.results_dir / "baseline_comparison.csv"
    if csv.exists():
        df = pd.read_csv(csv)
        row = df[df["Model"].str.startswith("Multimodal")]
        if not row.empty:
            r = row.iloc[0]
            card["f1"] = {t: float(r[f"{t} F1"]) for t in ["Humour", "Sarcasm", "Offensive", "Irony", "Emotion"]}
    ocr = default_config.results_dir / "ocr_evaluation.json"
    if ocr.exists():
        try:
            o = json.load(open(ocr, encoding="utf-8"))["test_after_postprocessing"]["overall"]
            card["ocr"] = (o["char_accuracy"], o["word_accuracy"])
        except Exception:
            pass
    return card


# ----------------------------------------------------------------------
# Rendering helpers
# ----------------------------------------------------------------------
def esc(s) -> str:
    return html.escape(str(s or ""))


def gt_badge(pred_label: str, gt_label: str) -> str:
    if not gt_label:
        return ""
    if pred_label.strip().lower() == gt_label.strip().lower():
        return f'<span class="gt ok">✓ Matches label</span>'
    return f'<span class="gt bad">✗ Label: {esc(gt_label)}</span>'


def prediction_tiles(result: dict, gt: dict | None) -> str:
    tiles = []
    for key, name, gt_key, desc in TASKS[:4]:
        p = result[key]
        conf = p["confidence"] * 100
        badge = gt_badge(p["label"], (gt or {}).get(gt_key, ""))
        tiles.append(
            f'<div class="tile"><div class="name">{name}</div>'
            f'<div class="label">{esc(p["label"])}</div>'
            f'<div class="meter" title="{conf:.1f}% confident"><div style="width:{conf:.1f}%"></div></div>'
            f'<div class="conf"><span>Confidence</span><span>{conf:.1f}%</span></div>'
            f'{badge}<div class="desc">{desc}</div></div>'
        )
    return '<div class="pred-grid">' + "".join(tiles) + "</div>"


def emotion_panel(result: dict, gt: dict | None) -> str:
    p = result["overall_sentiment"]
    probs = p.get("probabilities") or {p["label"]: p["confidence"]}
    rows = []
    for lbl, v in probs.items():
        pct = v * 100
        cls = "top" if lbl == p["label"] else ""
        rows.append(
            f'<div class="emo-row" title="{esc(lbl)}: {pct:.1f}%"><span class="k">{esc(lbl)}</span>'
            f'<div class="emo-bar"><div class="{cls}" style="width:{pct:.1f}%"></div></div>'
            f'<span class="v">{pct:.1f}%</span></div>'
        )
    badge = gt_badge(p["label"], (gt or {}).get("emotion", ""))
    return (
        '<div class="emo"><div style="display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;gap:.5rem">'
        f'<div><div class="name" style="font-size:.78rem;font-weight:600;color:{TEXT_2};text-transform:uppercase;letter-spacing:.05em">Emotion</div>'
        f'<div style="font-size:1.45rem;font-weight:750;color:{TEXT};margin:.1rem 0 .35rem">{esc(p["label"])}</div></div>'
        f'<div>{badge}</div></div>' + "".join(rows) + "</div>"
    )


def attribution_chart(attributions, title_metric: str):
    rows = [(str(w), float(v)) for w, v in attributions if str(w).strip()]
    if not rows:
        return None, None
    df = pd.DataFrame(rows, columns=["Word", "Weight"])
    df = df.reindex(df["Weight"].abs().sort_values(ascending=False).index).head(12).reset_index(drop=True)
    df["Effect"] = df["Weight"].apply(lambda v: "Supports prediction" if v >= 0 else "Opposes prediction")
    df["Rank"] = range(len(df))
    lim = max(df["Weight"].abs().max(), 1e-6) * 1.08

    base = alt.Chart(df)
    bars = base.mark_bar(cornerRadius=3, height={"band": 0.62}).encode(
        y=alt.Y("Word:N", sort=alt.EncodingSortField("Rank", order="ascending"), title=None,
                axis=alt.Axis(labelFontSize=13, labelColor=TEXT, labelLimit=240, ticks=False, domain=False)),
        x=alt.X("Weight:Q", title=title_metric, scale=alt.Scale(domain=[-lim, lim]),
                axis=alt.Axis(labelColor=TEXT_2, titleColor=TEXT_2, gridColor=GRID, domain=False, tickCount=5,
                              format="+.2~g")),
        color=alt.Color("Effect:N", scale=alt.Scale(domain=["Supports prediction", "Opposes prediction"],
                                                     range=[SUPPORT, OPPOSE]),
                        legend=alt.Legend(orient="top", title=None, labelColor=TEXT, labelFontSize=12, symbolType="square")),
        tooltip=[alt.Tooltip("Word:N"), alt.Tooltip("Weight:Q", format="+.3~g"), alt.Tooltip("Effect:N")],
    )
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#9aa0a6", strokeWidth=1).encode(x="x:Q")
    chart = ((zero + bars).properties(height=max(140, 30 * len(df) + 40), background="#ffffff")
             .configure_view(strokeWidth=0).configure(font="Source Sans Pro, sans-serif"))
    return chart, df[["Word", "Weight", "Effect"]]


# ----------------------------------------------------------------------
# Page
# ----------------------------------------------------------------------
def sidebar():
    card = model_card()
    with st.sidebar:
        st.markdown("### Model card")
        st.markdown(
            f'<p class="muted">Multimodal <b>ViT</b> (<code>{esc(default_config.vision_model_name)}</code>) + '
            f'<b>MuRIL</b> (<code>{esc(default_config.text_model_name)}</code>), five classification heads.</p>',
            unsafe_allow_html=True,
        )
        if "f1" in card:
            st.markdown('<div class="kv">Test-set macro F1 (450 memes)</div>', unsafe_allow_html=True)
            st.markdown(
                "".join(f'<div class="mc-row"><span>{t}</span><span>{v:.2f}</span></div>' for t, v in card["f1"].items()),
                unsafe_allow_html=True,
            )
        if "ocr" in card:
            ca, wa = card["ocr"]
            st.markdown('<div class="kv">OCR accuracy (Surya, test set)</div>', unsafe_allow_html=True)
            st.markdown(
                f'<div class="mc-row"><span>Characters</span><span>{ca:.0f}%</span></div>'
                f'<div class="mc-row"><span>Words</span><span>{wa:.0f}%</span></div>',
                unsafe_allow_html=True,
            )
        st.markdown('<div class="kv">Dataset</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="mc-row"><span>Train</span><span>2,040</span></div>'
            '<div class="mc-row"><span>Validation</span><span>510</span></div>'
            '<div class="mc-row"><span>Test</span><span>450</span></div>',
            unsafe_allow_html=True,
        )
        st.caption("Explanations show feature attribution, not proof of causation.")


def header():
    st.markdown(
        """
<div class="hero">
  <div>
    <div class="eyebrow">BTech S7 CSE Capstone · Explainable AI</div>
    <h1>Malayalam Meme Classifier</h1>
    <p>Reads a meme's image and text together to judge humour, sarcasm, offensiveness, irony and emotion,
       then shows <i>why</i> with Grad-CAM, LIME and SHAP.</p>
  </div>
  <div class="stats">
    <div class="stat"><b>3,000</b><span>annotated memes</span></div>
    <div class="stat"><b>5</b><span>tasks at once</span></div>
    <div class="stat"><b>ViT + MuRIL</b><span>image + text model</span></div>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )


def input_panel():
    """Left column. Returns (image_path, gt, model_text, explain_task, explain) or None."""
    with st.container(border=True, key="card_input"):
        st.markdown('<div class="section-title"><span class="step">1</span>Choose a meme</div>', unsafe_allow_html=True)
        source = st.segmented_control("Source", ["From dataset", "Upload"], default="From dataset",
                                      label_visibility="collapsed", key="source")

        img_path, gt = None, None
        if source == "Upload":
            up = st.file_uploader("Upload a meme image", type=["jpg", "jpeg", "png", "webp"], label_visibility="collapsed")
            if up is not None:
                img_path = default_config.project_root / "temp_uploads" / Path(up.name).name
                img_path.parent.mkdir(parents=True, exist_ok=True)
                img_path.write_bytes(up.getbuffer())
        else:
            names = list_dataset_images()
            test_names = test_split_names()
            c1, c2 = st.columns([5, 1], vertical_alignment="bottom")
            with c2:
                if st.button("🎲", width="stretch", help="Random meme from the 450 test memes"):
                    pool = sorted(test_names) or names
                    st.session_state["sample"] = random.choice(pool)
            with c1:
                options = [NO_SAMPLE] + names
                choice = st.selectbox(
                    f"Search {len(names):,} memes", options, key="sample",
                    format_func=lambda n: n if n == NO_SAMPLE else (f"{n}  ·  test" if n in test_names else n),
                )
            if choice and choice != NO_SAMPLE:
                img_path = default_config.memes_400_dir / choice
                gt = ground_truth(choice)

        if img_path is None:
            st.markdown('<p class="muted" style="margin-top:.6rem">Pick a meme from the dataset or upload your own image.</p>',
                        unsafe_allow_html=True)
            return None

        st.image(Image.open(img_path), width="stretch")
        if gt and gt.get("language"):
            tag = "test meme (unseen in training)" if img_path.name in test_split_names() else "training meme"
            st.markdown(f'<p class="muted">{esc(img_path.name)} · {esc(gt["language"])} · {tag}</p>', unsafe_allow_html=True)

        st.markdown('<div class="section-title" style="margin-top:.6rem"><span class="step">2</span>Meme text</div>',
                    unsafe_allow_html=True)
        preset = (gt or {}).get("text", "")
        model_text = st.text_area(
            "Meme text (what the model reads)",
            value=preset,
            key=f"text::{img_path.name}",
            height=110,
            placeholder="Leave empty to read the text from the image with OCR",
            help="Dataset memes are pre-filled with the human transcription. Clear it to test the OCR instead.",
        )

        st.markdown('<div class="section-title" style="margin-top:.4rem"><span class="step">3</span>Explain</div>',
                    unsafe_allow_html=True)
        explain_task = st.selectbox("Explain which prediction?", [k for k, *_ in TASKS],
                                    format_func=lambda k: TASK_NAMES[k], key="explain_task")
        explain = st.toggle("Generate explanations (Grad-CAM, LIME, SHAP)", value=True,
                            help="Takes a few seconds. Turn off for predictions only.")

        run = st.button("Analyze meme", type="primary", width="stretch", icon=":material/auto_awesome:")
        if run:
            with st.status("Analyzing meme…", expanded=False) as status:
                predictor = get_predictor()
                status.update(label="Reading text and image…" if not model_text.strip() else "Running the model…")
                result = predictor.predict(
                    image_path=img_path,
                    text_corrected=model_text if model_text.strip() else None,
                    text_ocr=None,
                    explain_task=explain_task,
                    generate_explanations=explain,
                )
                status.update(label="Done", state="complete")
            st.session_state["analysis"] = {
                "result": result, "gt": gt, "image": str(img_path),
                "task": explain_task, "explained": explain, "typed_text": bool(model_text.strip()),
            }
        return img_path


def results_panel(current_image):
    analysis = st.session_state.get("analysis")
    with st.container(border=True, key="card_results"):
        if not analysis:
            st.markdown(
                """
<div class="empty"><div class="big">🎭</div><h3>No analysis yet</h3>
<div>Results appear here, and stay while you explore.</div>
<ol><li>Pick a dataset meme (🎲 for a random one) or upload one</li>
<li>Check the meme text, or clear it to use OCR</li>
<li>Press <b>Analyze meme</b></li></ol></div>""",
                unsafe_allow_html=True,
            )
            return

        result, gt = analysis["result"], analysis["gt"]
        img = Path(analysis["image"])
        if current_image is not None and Path(current_image) != img:
            st.info(f"Showing the last analysis ({img.name}). Press **Analyze meme** to analyze the new selection.",
                    icon=":material/history:")

        st.markdown('<div class="section-title">Predictions</div>', unsafe_allow_html=True)
        sub = "Checked against the human labels for this dataset meme." if gt else "No human labels for uploaded memes."
        st.markdown(f'<p class="section-sub">{sub}</p>', unsafe_allow_html=True)
        st.markdown(prediction_tiles(result, gt), unsafe_allow_html=True)
        st.markdown(emotion_panel(result, gt), unsafe_allow_html=True)

        # Text the model read
        source = "typed / human transcription" if analysis["typed_text"] else "read by OCR"
        st.markdown(f'<div class="kv">Text the model read · {source}</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="meme-text">{esc(result.get("text_corrected")) or "<i>(no text found)</i>"}</div>',
                    unsafe_allow_html=True)
        if gt and (gt.get("translation") or gt.get("explanation")):
            with st.expander("Annotator notes (translation & explanation)"):
                if gt.get("translation"):
                    st.markdown(f'<div class="kv" style="margin-top:0">English translation</div><div>{esc(gt["translation"])}</div>',
                                unsafe_allow_html=True)
                if gt.get("explanation"):
                    st.markdown(f'<div class="kv">Why annotators labelled it this way</div><div>{esc(gt["explanation"])}</div>',
                                unsafe_allow_html=True)

    # Explanations
    task = analysis["task"]
    pred = result.get(task, {})
    with st.container(border=True, key="card_xai"):
        st.markdown(f'<div class="section-title">Why “{esc(pred.get("label", ""))}” for {TASK_NAMES[task]}?</div>',
                    unsafe_allow_html=True)
        if not analysis["explained"]:
            st.markdown('<p class="section-sub">Explanations were turned off for this run. Turn on '
                        '<b>Generate explanations</b> and analyze again.</p>', unsafe_allow_html=True)
            return
        st.markdown('<p class="section-sub">Which parts of the image and which words pushed the model toward this answer.</p>',
                    unsafe_allow_html=True)
        t_img, t_lime, t_shap, t_sum = st.tabs(["🖼️ Image focus", "🔤 Words · LIME", "🧮 Words · SHAP", "📝 Summary"])

        with t_img:
            c1, c2 = st.columns(2)
            with c1:
                st.image(str(img), caption="Original", width="stretch")
            with c2:
                gp = result.get("gradcam_path")
                if gp and Path(gp).exists():
                    st.image(gp, caption="Grad-CAM: warmer = more influence", width="stretch")
                else:
                    st.info("Grad-CAM heatmap was not generated.")

        for tab, key, metric, blurb in [
            (t_lime, "lime_explanation", "LIME weight",
             "LIME removes words at random (500 times) and fits a simple model to see which words matter."),
            (t_shap, "shap_explanation", "Shapley value",
             "SHAP measures each word's average contribution across many word orderings (true Shapley estimate)."),
        ]:
            with tab:
                st.markdown(f'<p class="muted">{blurb}</p>', unsafe_allow_html=True)
                chart, table = attribution_chart(result.get(key) or [], metric)
                if chart is None:
                    st.info("No word attributions (the meme has no text).")
                else:
                    st.altair_chart(chart, width="stretch", theme=None)
                    if table["Weight"].abs().max() < 1e-3:
                        st.caption("All weights are tiny: the words barely changed this prediction, "
                                   "which the model is basing almost entirely on the image.")
                    with st.expander("Show as table"):
                        st.dataframe(table, hide_index=True, width="stretch",
                                     column_config={"Weight": st.column_config.NumberColumn(format="%+.5f")})

        with t_sum:
            st.markdown(f'<div class="meme-text" style="font-size:.95rem">{esc(result.get("summary"))}</div>',
                        unsafe_allow_html=True)
            st.caption(result.get("disclaimer", ""))


def main():
    sidebar()
    header()
    left, right = st.columns([0.95, 1.45], gap="large")
    with left:
        current = input_panel()
    with right:
        results_panel(current)


if __name__ == "__main__":
    main()
