"""
OCR post-processing for Surya output.

1. Line filtering - drops text the human transcriptions leave out (watermarks,
   page names, logos): low-confidence lines, lines much smaller than the meme's
   main caption, small lines hugging the image edges, and lines made mostly of
   known watermark words (blocklist learned from training memes).
2. Vocabulary correction - snaps OCR words that are not in the training
   vocabulary to the closest frequent vocabulary word within a small edit
   distance (fixes look-alike Malayalam letter confusions such as റെ -> ഹെ).

All thresholds live in OCRPostConfig; defaults are tuned by evaluate_ocr.py on
training memes (never on the test split).
"""

import json
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

_BR_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)
_TAG_RE = re.compile(r"<[^>]+>")
# Watermark words learned from training memes by evaluate_ocr.py
OCR_BLOCKLIST_PATH = Path(__file__).resolve().parent / "ocr_blocklist.json"
_TOKEN_STRIP = "\"'“”‘’.,!?;:()[]{}<>*#@-–—_/\\|~`^"


def normalize_text(text: str) -> str:
    """NFC-normalise, lowercase, and collapse whitespace (used for metrics and matching)."""
    text = unicodedata.normalize("NFC", str(text or "")).lower()
    return re.sub(r"\s+", " ", text).strip()


def _core(token: str) -> Tuple[str, str, str]:
    """Splits a token into (leading punctuation, core, trailing punctuation)."""
    start, end = 0, len(token)
    while start < end and token[start] in _TOKEN_STRIP:
        start += 1
    while end > start and token[end - 1] in _TOKEN_STRIP:
        end -= 1
    return token[:start], token[start:end], token[end:]


def levenshtein(a: Sequence, b: Sequence) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


@dataclass
class OCRPostConfig:
    # Drop lines whose recognition confidence is below this
    min_confidence: float = 0.25
    # Drop lines whose per-line height is below this fraction of the tallest line (0 = off)
    min_rel_height: float = 0.0
    # Drop lines inside this margin (fraction of width/height) of an image edge ... (0 = off)
    edge_margin: float = 0.0
    # ... but only when they are also shorter than this fraction of the tallest line
    edge_rel_height: float = 0.7
    # Drop lines where at least this share of words are known watermark words (0 = off)
    blocklist_share: float = 0.0
    # Max edit distance for vocabulary correction (0 = off)
    vocab_max_distance: int = 0
    # Only correct words at least this many characters long
    vocab_min_len: int = 4

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_config(cls, config: Any) -> "OCRPostConfig":
        """Reads the ocr_* post-processing fields from utils.config.Config."""
        return cls(
            min_confidence=getattr(config, "ocr_min_confidence", 0.25),
            min_rel_height=getattr(config, "ocr_min_rel_height", 0.0),
            edge_margin=getattr(config, "ocr_edge_margin", 0.0),
            edge_rel_height=getattr(config, "ocr_edge_rel_height", 0.7),
            blocklist_share=getattr(config, "ocr_blocklist_share", 0.0),
            vocab_max_distance=getattr(config, "ocr_vocab_max_distance", 0),
            vocab_min_len=getattr(config, "ocr_vocab_min_len", 4),
        )


# ----------------------------------------------------------------------
# Raw line representation
# ----------------------------------------------------------------------
def split_line(text: str) -> Tuple[str, int]:
    """Surya can merge several visual lines into one box joined by <br>. Returns (text, n_lines)."""
    parts = [p.strip() for p in _BR_RE.split(text or "")]
    parts = [_TAG_RE.sub(" ", p).strip() for p in parts if p.strip()]
    return " ".join(parts), max(1, len(parts))


def line_height(line: Dict[str, Any]) -> float:
    """Height of one visual text line (box height / number of merged lines)."""
    x0, y0, x1, y1 = line["bbox"]
    return max(0.0, float(y1) - float(y0)) / max(1, int(line.get("n_lines", 1)))


# ----------------------------------------------------------------------
# 1. Line filtering
# ----------------------------------------------------------------------
def filter_lines(
    lines: List[Dict[str, Any]],
    img_size: Tuple[int, int],
    cfg: OCRPostConfig,
    blocklist: Optional[Set[str]] = None,
) -> List[Dict[str, Any]]:
    """
    lines: [{"text", "confidence", "bbox": [x0,y0,x1,y1], "n_lines"}] in reading order.
    Returns the kept lines (order preserved).
    """
    if not lines:
        return []
    W, H = float(img_size[0]), float(img_size[1])
    lines = [l for l in lines if l.get("text") and float(l.get("confidence", 1.0)) >= cfg.min_confidence]
    if not lines:
        return []
    tallest = max(line_height(l) for l in lines) or 1.0

    kept = []
    for l in lines:
        rel_h = line_height(l) / tallest
        if cfg.min_rel_height > 0 and rel_h < cfg.min_rel_height:
            continue
        if cfg.edge_margin > 0 and rel_h < cfg.edge_rel_height:
            x0, y0, x1, y1 = l["bbox"]
            m = cfg.edge_margin
            near_edge = y0 < m * H or y1 > (1 - m) * H or x0 < m * W or x1 > (1 - m) * W
            if near_edge:
                continue
        if cfg.blocklist_share > 0 and blocklist:
            toks = [_core(t)[1] for t in normalize_text(l["text"]).split()]
            toks = [t for t in toks if t]
            if toks and sum(t in blocklist for t in toks) / len(toks) >= cfg.blocklist_share:
                continue
        kept.append(l)
    return kept


def build_blocklist(
    ocr_lines_by_meme: Dict[str, List[Dict[str, Any]]],
    gt_by_meme: Dict[str, str],
    min_memes: int = 3,
    max_gt_memes: int = 1,
) -> Set[str]:
    """
    Learns watermark words from training memes: words that appear in OCR lines
    absent from the human transcription in >= min_memes memes, and occur in the
    transcriptions of at most max_gt_memes memes.
    """
    extra_count: Counter = Counter()
    gt_count: Counter = Counter()
    for name, gt in gt_by_meme.items():
        gt_tokens = {_core(t)[1] for t in normalize_text(gt).split()} - {""}
        gt_count.update(gt_tokens)
        extra_tokens = set()
        for l in ocr_lines_by_meme.get(name, []):
            toks = {_core(t)[1] for t in normalize_text(l["text"]).split()} - {""}
            if toks and len(toks & gt_tokens) / len(toks) < 0.3:
                extra_tokens |= toks
        extra_count.update(extra_tokens)
    return {t for t, n in extra_count.items() if n >= min_memes and gt_count.get(t, 0) <= max_gt_memes and len(t) >= 2}


# ----------------------------------------------------------------------
# 2. Vocabulary correction (symmetric-delete lookup, SymSpell-style)
# ----------------------------------------------------------------------
class VocabCorrector:
    def __init__(self, texts: Iterable[str], max_distance: int = 2, min_len: int = 4):
        self.max_distance = max_distance
        self.min_len = min_len
        self.freq: Counter = Counter()
        for t in texts:
            for tok in normalize_text(t).split():
                core = _core(tok)[1]
                if core:
                    self.freq[core] += 1
        self._deletes: Dict[str, List[str]] = {}
        for word in self.freq:
            for d in self._delete_variants(word, max_distance):
                self._deletes.setdefault(d, []).append(word)

    @staticmethod
    def _delete_variants(word: str, depth: int) -> Set[str]:
        out = {word}
        frontier = {word}
        for _ in range(depth):
            nxt = set()
            for w in frontier:
                for i in range(len(w)):
                    nxt.add(w[:i] + w[i + 1:])
            out |= nxt
            frontier = nxt
        return out

    def best_match(self, word: str, max_distance: int) -> Optional[str]:
        if word in self.freq:
            return word
        candidates = set()
        for d in self._delete_variants(word, max_distance):
            candidates.update(self._deletes.get(d, ()))
        best, best_key = None, None
        for c in candidates:
            dist = levenshtein(word, c)
            if dist <= max_distance:
                key = (dist, -self.freq[c])
                if best_key is None or key < best_key:
                    best, best_key = c, key
        return best

    def correct(self, text: str, max_distance: Optional[int] = None, min_len: Optional[int] = None) -> str:
        max_distance = self.max_distance if max_distance is None else min(max_distance, self.max_distance)
        min_len = self.min_len if min_len is None else min_len
        if max_distance <= 0:
            return text
        out = []
        for tok in str(text).split():
            lead, core, trail = _core(tok)
            norm = unicodedata.normalize("NFC", core).lower()
            if len(norm) >= min_len and norm not in self.freq:
                # Allow distance 2 only for longer words, to avoid over-correcting short ones
                dist = max_distance if len(norm) >= 7 else min(1, max_distance)
                match = self.best_match(norm, dist)
                if match and match != norm:
                    if core.isupper():
                        match = match.upper()
                    elif core[:1].isupper():
                        match = match[:1].upper() + match[1:]
                    core = match
            out.append(lead + core + trail)
        return " ".join(out)


# ----------------------------------------------------------------------
# Training-split helpers (vocabulary + blocklist used by the app)
# ----------------------------------------------------------------------
def training_split(config: Any):
    """Same seeded split as train_model.py: returns (train_df, test_df)."""
    import pandas as pd
    df = pd.read_excel(config.annotations_xlsx)
    test_df = df.sample(frac=0.15, random_state=config.seed)
    train_df = df.drop(test_df.index)
    return train_df, test_df


def load_training_vocab(config: Any, max_distance: int = 2, min_len: int = 4) -> Optional[VocabCorrector]:
    """Builds the correction vocabulary from training-split transcriptions only."""
    try:
        train_df, _ = training_split(config)
        texts = train_df["Meme_Text_Original"].dropna().astype(str).tolist()
        return VocabCorrector(texts, max_distance=max_distance, min_len=min_len)
    except Exception as e:
        print(f"[OCR] Could not build correction vocabulary: {e}")
        return None


def load_blocklist(path: Path) -> Set[str]:
    try:
        with open(path, encoding="utf-8") as f:
            return set(json.load(f).get("words", []))
    except Exception:
        return set()
