"""
Malayalam OCR Module
Extracts Malayalam and English code-mixed text from meme images using:
1. Surya OCR (0.17.x) on GPU/CPU for high-accuracy multilingual Malayalam + English scene text.
2. GPU-accelerated CRAFT text-box detection + OpenCV line enhancement + Tesseract OCR (`mal+eng`).
3. Graceful fallback to EasyOCR if needed.
"""

import os
import re
import shutil
from pathlib import Path
from typing import List, Dict, Any, Optional, Union, Tuple
import numpy as np
from PIL import Image
import torch

from preprocessing.text_preprocessing import MalayalamTextPreprocessor
from preprocessing.ocr_postprocess import OCRPostConfig, VocabCorrector, filter_lines, split_line

SURYA_AVAILABLE = False
try:
    from surya.foundation import FoundationPredictor
    from surya.recognition import RecognitionPredictor
    from surya.detection import DetectionPredictor
    SURYA_AVAILABLE = True
except ImportError:
    pass

CV2_AVAILABLE = False
try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    pass

TESSERACT_AVAILABLE = False
try:
    import pytesseract
    from pytesseract import Output as TesseractOutput
    TESSERACT_AVAILABLE = True
except ImportError:
    pass

EASYOCR_AVAILABLE = False
try:
    import easyocr
    EASYOCR_AVAILABLE = True
except ImportError:
    pass

_MAL_CHAR_RE = re.compile(r"[\u0D00-\u0D7F]")
_ALNUM_OR_MAL_RE = re.compile(r"[\u0D00-\u0D7FA-Za-z0-9]")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_REPEAT_LOOP_RE = re.compile(r"(.)\1{5,}")


class MalayalamOCR:
    """
    Robust OCR engine supporting Malayalam script and English/Manglish.
    Uses Surya OCR as primary extractor (when `engine="surya"`), with GPU CRAFT +
    OpenCV-enhanced Tesseract (`mal+eng`) and EasyOCR fallbacks.
    """

    def __init__(
        self,
        languages: Optional[List[str]] = None,
        confidence_threshold: float = 0.35,
        gpu: Optional[bool] = None,
        tesseract_cmd: Optional[str] = None,
        tessdata_dir: Optional[Union[str, Path]] = None,
        engine: str = "surya",
        use_text_detector: bool = True,
        post_config: Optional[OCRPostConfig] = None,
        vocab: Optional[VocabCorrector] = None,
        blocklist: Optional[set] = None,
    ):
        self.languages = languages or ["mal", "eng"]
        self.confidence_threshold = confidence_threshold
        self.gpu = torch.cuda.is_available() if gpu is None else gpu
        self.engine = engine.lower()
        self.use_text_detector = use_text_detector
        self.preprocessor = MalayalamTextPreprocessor()
        self.reader = None
        # Surya line filtering / vocabulary correction (see preprocessing/ocr_postprocess.py).
        # The default config reproduces the original behaviour (confidence >= 0.25 only).
        self.post_config = post_config or OCRPostConfig(min_confidence=min(confidence_threshold, 0.25))
        self.vocab = vocab
        self.blocklist = blocklist or set()

        self._surya_foundation = None
        self._surya_recognition = None
        self._surya_detection = None

        project_root = Path(__file__).resolve().parent.parent
        self.tessdata_dir = Path(tessdata_dir) if tessdata_dir else project_root / "tessdata"

        self.tesseract_ready = self._configure_tesseract(tesseract_cmd)

    def _init_surya(self) -> bool:
        """Lazily initializes Surya OCR predictors."""
        if not SURYA_AVAILABLE:
            return False
        if self._surya_recognition is not None and self._surya_detection is not None:
            return True
        try:
            device = "cuda" if self.gpu and torch.cuda.is_available() else "cpu"
            self._surya_foundation = FoundationPredictor(device=device)
            self._surya_recognition = RecognitionPredictor(self._surya_foundation)
            self._surya_detection = DetectionPredictor(device=device)
            return True
        except Exception as e:
            print(f"[MalayalamOCR] Could not initialize Surya OCR: {e}")
            self._surya_recognition = None
            self._surya_detection = None
            return False

    def surya_raw_lines(self, pil_img: Image.Image) -> Optional[List[Dict[str, Any]]]:
        """
        Runs Surya detection + recognition and returns every line before filtering:
        [{"text", "confidence", "bbox": [x0, y0, x1, y1], "n_lines"}] in Surya's order.
        Only obvious junk (empty text, repetition loops) is removed here.
        """
        if not self._init_surya():
            return None
        try:
            preds = self._surya_recognition([pil_img], det_predictor=self._surya_detection)
        except Exception as e:
            print(f"[MalayalamOCR] Surya OCR failed: {e}")
            return None
        if not preds or not preds[0].text_lines:
            return []
        lines = []
        for line in preds[0].text_lines:
            text, n_lines = split_line(getattr(line, "text", "") or "")
            if not text:
                continue
            if _REPEAT_LOOP_RE.search(text) or (len(text) >= 6 and len(set(text)) <= 2):
                continue
            bbox = getattr(line, "bbox", None) or [0, 0, 0, 0]
            lines.append({
                "text": text,
                "confidence": float(getattr(line, "confidence", 1.0) or 0.0),
                "bbox": [float(v) for v in bbox],
                "n_lines": n_lines,
            })
        return lines

    def postprocess_lines(
        self, lines: List[Dict[str, Any]], img_size: Tuple[int, int]
    ) -> Tuple[str, List[Dict[str, Any]]]:
        """Applies line filtering then vocabulary correction; returns the joined text."""
        kept = filter_lines(lines, img_size, self.post_config, blocklist=self.blocklist)
        text = " ".join(l["text"] for l in kept)
        if self.vocab is not None and self.post_config.vocab_max_distance > 0:
            text = self.vocab.correct(
                text, max_distance=self.post_config.vocab_max_distance, min_len=self.post_config.vocab_min_len
            )
        return text, kept

    def _extract_with_surya(self, pil_img: Image.Image) -> Optional[Dict[str, Any]]:
        """Runs Surya OCR, then filtering and vocabulary correction."""
        lines = self.surya_raw_lines(pil_img)
        if not lines:
            return None
        raw_text, kept = self.postprocess_lines(lines, pil_img.size)
        if not raw_text.strip():
            return None
        cleaned = self.preprocessor.clean(raw_text)
        if not cleaned:
            return None
        return {
            "raw_text": raw_text,
            "cleaned_text": cleaned,
            "detections": [
                {"bbox": l["bbox"], "text": l["text"], "confidence": round(l["confidence"], 4)} for l in kept
            ],
            "model_used": "surya_ocr",
        }

    def _configure_tesseract(self, tesseract_cmd: Optional[str] = None) -> bool:
        """Locates Tesseract binary and configures TESSDATA_PREFIX for Malayalam."""
        if not TESSERACT_AVAILABLE:
            return False

        cmd = tesseract_cmd or shutil.which("tesseract")
        if not cmd and os.name == "nt":
            win_default = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
            if win_default.exists():
                cmd = str(win_default)

        if not cmd or not Path(cmd).exists():
            return False

        pytesseract.pytesseract.tesseract_cmd = cmd

        if (self.tessdata_dir / "mal.traineddata").exists():
            os.environ["TESSDATA_PREFIX"] = str(self.tessdata_dir.resolve())

        try:
            available_langs = set(pytesseract.get_languages(config=""))
            return "mal" in available_langs or "eng" in available_langs
        except Exception:
            return True

    def _tesseract_lang_str(self) -> str:
        """Maps configured language codes to Tesseract language string."""
        lang_map = {"ml": "mal", "mal": "mal", "en": "eng", "eng": "eng"}
        mapped = []
        for lang in self.languages:
            code = lang_map.get(lang.lower(), lang.lower())
            if code not in mapped:
                mapped.append(code)
        return "+".join(mapped) if mapped else "mal+eng"

    @staticmethod
    def _upscale_bgr(bgr: np.ndarray, min_width: int = 1200, max_width: int = 2200) -> np.ndarray:
        """Upscales low-resolution meme images so small Malayalam matras are legible."""
        h, w = bgr.shape[:2]
        if w < min_width:
            scale = min(min_width / max(w, 1), 3.0)
        elif w > max_width:
            scale = max_width / w
        else:
            scale = 1.5 if w < 900 else 1.0

        if abs(scale - 1.0) > 0.05:
            return cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)
        return bgr

    def _build_enhanced_views(
        self,
        bgr: np.ndarray,
        is_crop: bool = False,
    ) -> List[Tuple[str, np.ndarray]]:
        """Generates complementary enhanced image views for meme text extraction."""
        if is_crop:
            h, w = bgr.shape[:2]
            if h < 72:
                scale = min(72.0 / max(h, 1), 4.0)
                bgr = cv2.resize(bgr, (max(int(w * scale), 1), int(h * scale)), interpolation=cv2.INTER_CUBIC)
        else:
            bgr = self._upscale_bgr(bgr)

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
        blur = cv2.GaussianBlur(clahe, (0, 0), 1.0)
        sharp_gray = cv2.addWeighted(clahe, 1.5, blur, -0.5, 0)

        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        white_mask = cv2.inRange(hsv, np.array([0, 0, 185]), np.array([180, 65, 255]))
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_CLOSE, kernel)
        white_text_inv = 255 - white_mask

        denoised = cv2.bilateralFilter(gray, 7, 50, 50)
        _, otsu = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        if is_crop:
            pad = 12
            sharp_gray = cv2.copyMakeBorder(sharp_gray, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
            white_text_inv = cv2.copyMakeBorder(white_text_inv, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
            otsu = cv2.copyMakeBorder(otsu, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)

        return [
            ("sharp_gray", sharp_gray),
            ("white_text_inv", white_text_inv),
            ("otsu", otsu),
        ]

    def _run_tesseract_on_view(
        self,
        img_input: Union[np.ndarray, Image.Image],
        lang_str: str,
        psm: int,
        min_conf: float,
    ) -> Tuple[str, List[Dict[str, Any]], float]:
        """Runs Tesseract image_to_data on one view/PSM and returns (raw_text, detections, score)."""
        config = f"--oem 3 --psm {psm}"
        data = pytesseract.image_to_data(
            img_input,
            lang=lang_str,
            config=config,
            output_type=TesseractOutput.DICT,
        )

        words = []
        detections = []
        score = 0.0
        n_items = len(data.get("text", []))
        for i in range(n_items):
            text = (data["text"][i] or "").strip()
            if not text or not _ALNUM_OR_MAL_RE.search(text):
                continue
            try:
                conf = float(data["conf"][i])
            except (ValueError, TypeError):
                conf = -1.0
            if conf < min_conf:
                continue
            if len(text) == 1 and not _MAL_CHAR_RE.search(text) and not text.isdigit():
                continue

            x = int(data["left"][i])
            y = int(data["top"][i])
            w = int(data["width"][i])
            h = int(data["height"][i])
            words.append(text)
            detections.append({
                "bbox": [[x, y], [x + w, y], [x + w, y + h], [x, y + h]],
                "text": text,
                "confidence": round(conf / 100.0, 4),
            })

            mal_chars = len(_MAL_CHAR_RE.findall(text))
            score += (conf / 100.0) * (1.0 + 0.5 * mal_chars)

        return " ".join(words), detections, score

    def _detect_text_boxes(self, pil_img: Image.Image) -> List[Tuple[int, int, int, int]]:
        """Uses EasyOCR CRAFT detector (GPU when available) to find text bounding boxes."""
        if not self.use_text_detector or not EASYOCR_AVAILABLE:
            return []
        reader = self._get_reader()
        if reader is None:
            return []
        try:
            np_rgb = np.array(pil_img)
            h_list, _ = reader.detect(np_rgb, canvas_size=1280)
            if not h_list or not h_list[0]:
                return []
            boxes = []
            img_h, img_w = np_rgb.shape[:2]
            for box in h_list[0]:
                x1, x2, y1, y2 = [int(v) for v in box]
                x1 = max(0, x1 - 6)
                y1 = max(0, y1 - 4)
                x2 = min(img_w, x2 + 6)
                y2 = min(img_h, y2 + 4)
                if (x2 - x1) >= 12 and (y2 - y1) >= 10:
                    boxes.append((x1, y1, x2, y2))
            boxes.sort(key=lambda b: (b[1] // 20, b[0]))
            return boxes
        except Exception as e:
            print(f"[MalayalamOCR] CRAFT detection failed: {e}")
            return []

    def _extract_with_craft_tesseract(self, pil_img: Image.Image) -> Optional[Dict[str, Any]]:
        """Detects text boxes via CRAFT, enhances each crop, and reads lines with Tesseract --psm 7."""
        if not self.tesseract_ready or not CV2_AVAILABLE:
            return None

        boxes = self._detect_text_boxes(pil_img)
        if not boxes:
            return None

        rgb = np.array(pil_img.convert("RGB"))
        bgr_full = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        lang_str = self._tesseract_lang_str()
        min_conf = max(self.confidence_threshold * 100.0, 30.0)

        line_texts = []
        all_detections = []
        for x1, y1, x2, y2 in boxes:
            crop_bgr = bgr_full[y1:y2, x1:x2]
            views = self._build_enhanced_views(crop_bgr, is_crop=True)

            best_txt = ""
            best_score = -1.0
            best_conf = 0.0
            for _, view_img in views:
                try:
                    txt, dets, sc = self._run_tesseract_on_view(view_img, lang_str, psm=7, min_conf=min_conf)
                    if txt and sc > best_score:
                        best_score = sc
                        best_txt = txt
                        best_conf = sum(d["confidence"] for d in dets) / max(len(dets), 1)
                except Exception:
                    continue

            if best_txt:
                line_texts.append(best_txt)
                all_detections.append({
                    "bbox": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
                    "text": best_txt,
                    "confidence": round(best_conf, 4),
                })

        if not line_texts:
            return None

        raw_text = " ".join(line_texts)
        cleaned = self.preprocessor.clean(raw_text)
        if not cleaned:
            return None

        return {
            "raw_text": raw_text,
            "cleaned_text": cleaned,
            "detections": all_detections,
            "model_used": f"craft_tesseract_{lang_str}_psm7",
        }

    def _extract_with_tesseract(self, pil_img: Image.Image) -> Optional[Dict[str, Any]]:
        """Runs Tesseract OCR across enhanced whole-image views and selects the best result."""
        if not self.tesseract_ready:
            return None

        lang_str = self._tesseract_lang_str()
        min_conf = max(self.confidence_threshold * 100.0, 35.0)
        if CV2_AVAILABLE:
            bgr = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)
            views: List[Tuple[str, Union[np.ndarray, Image.Image]]] = self._build_enhanced_views(bgr, is_crop=False)
        else:
            views = [("raw", pil_img)]

        best_result: Optional[Dict[str, Any]] = None
        best_score = -1.0

        for view_name, view_img in views:
            for psm in (3, 6):
                try:
                    raw_text, detections, score = self._run_tesseract_on_view(
                        view_img, lang_str, psm=psm, min_conf=min_conf
                    )
                except Exception as e:
                    print(f"[MalayalamOCR] Tesseract failed ({view_name}, psm={psm}): {e}")
                    continue

                if raw_text and score > best_score:
                    cleaned = self.preprocessor.clean(raw_text)
                    if cleaned:
                        best_score = score
                        best_result = {
                            "raw_text": raw_text,
                            "cleaned_text": cleaned,
                            "detections": detections,
                            "model_used": f"tesseract_{lang_str}_{view_name}_psm{psm}",
                        }

        if best_result is None:
            for view_name, view_img in views[:2]:
                try:
                    raw_text, detections, _ = self._run_tesseract_on_view(
                        view_img, lang_str, psm=11, min_conf=min_conf
                    )
                    if raw_text:
                        cleaned = self.preprocessor.clean(raw_text)
                        if cleaned:
                            return {
                                "raw_text": raw_text,
                                "cleaned_text": cleaned,
                                "detections": detections,
                                "model_used": f"tesseract_{lang_str}_{view_name}_psm11",
                            }
                except Exception:
                    continue

        return best_result

    def _get_reader(self):
        """Initializes EasyOCR reader instance on demand (used for CRAFT detection & fallback)."""
        if self.reader is None and EASYOCR_AVAILABLE:
            try:
                langs = [l for l in self.languages if l in ["en", "hi", "ta", "te", "kn"]] or ["en"]
                self.reader = easyocr.Reader(langs, gpu=self.gpu)
            except Exception:
                self.reader = None
        return self.reader

    def extract_text(
        self,
        image_input: Union[str, Path, np.ndarray, Image.Image],
    ) -> Dict[str, Any]:
        """
        Extracts Malayalam and English text from meme image.
        Uses Surya OCR first (when `engine="surya"`), then GPU CRAFT + Tesseract,
        whole-image Tesseract, or EasyOCR.
        """
        if isinstance(image_input, Image.Image):
            pil_img = image_input.convert("RGB")
        elif isinstance(image_input, (str, Path)):
            img_path = Path(image_input)
            if not img_path.exists():
                return {"raw_text": "", "cleaned_text": "", "detections": [], "model_used": "none"}
            pil_img = Image.open(img_path).convert("RGB")
        elif isinstance(image_input, np.ndarray):
            pil_img = Image.fromarray(image_input).convert("RGB")
        else:
            return {"raw_text": "", "cleaned_text": "", "detections": [], "model_used": "none"}

        # 1. Primary: Surya OCR
        if self.engine == "surya" and SURYA_AVAILABLE:
            surya_res = self._extract_with_surya(pil_img)
            if surya_res is not None:
                return surya_res

        # 2. CRAFT text-box detection + line-crop Tesseract OCR
        if self.engine in ("surya", "tesseract") and self.tesseract_ready:
            craft_res = self._extract_with_craft_tesseract(pil_img)
            if craft_res is not None:
                return craft_res

            tess_res = self._extract_with_tesseract(pil_img)
            if tess_res is not None:
                return tess_res

        # 3. Fallback: EasyOCR English/Latin
        try:
            reader = self._get_reader()
            if reader is not None:
                np_arr = np.array(pil_img)
                results = reader.readtext(np_arr)
                valid = []
                for bbox, text, conf in results:
                    if conf >= self.confidence_threshold and text.strip():
                        top_y = min(pt[1] for pt in bbox)
                        valid.append((top_y, text.strip(), conf, bbox))
                valid.sort(key=lambda item: item[0])
                raw_text = " ".join([v[1] for v in valid])
                cleaned = self.preprocessor.clean(raw_text)
                return {
                    "raw_text": raw_text,
                    "cleaned_text": cleaned,
                    "detections": [{"bbox": v[3], "text": v[1], "confidence": float(v[2])} for v in valid],
                    "model_used": "easyocr_fallback",
                }
        except Exception:
            pass

        return {
            "raw_text": "",
            "cleaned_text": "",
            "detections": [],
            "model_used": "none",
        }
