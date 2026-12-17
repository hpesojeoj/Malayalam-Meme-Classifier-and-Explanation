"""
OCR benchmark for the app's OCR (Surya + post-processing).

Compares OCR output with the human transcription (Meme_Text_Original) using
character and word error rates (CER / WER), per language.

Steps:
  1. Run Surya once per meme and cache its raw lines (data/processed/ocr_cache.json),
     so post-processing settings can be compared without re-running OCR.
  2. Tune the line filters and vocabulary correction on a sample of TRAINING memes
     (the correction vocabulary excludes those memes while tuning).
  3. Report baseline vs tuned on the 450 held-out TEST memes and save
     results/ocr_evaluation.json (+ preprocessing/ocr_blocklist.json if used).

Examples:
  python evaluate_ocr.py                    # full run (OCR ~2.5 s per uncached meme on GPU)
  python evaluate_ocr.py --tune_samples 150 # quicker tuning
  python evaluate_ocr.py --no_tune          # report current config settings only
"""

import sys
import json
import time
import argparse
import itertools
from pathlib import Path
from typing import Any, Dict, List

_project_root = Path(__file__).resolve().parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from PIL import Image
from tqdm import tqdm

from utils.config import default_config
from preprocessing.ocr import MalayalamOCR
from preprocessing.ocr_postprocess import (
    OCRPostConfig, VocabCorrector, build_blocklist, filter_lines, levenshtein,
    normalize_text, training_split, load_blocklist, OCR_BLOCKLIST_PATH,
)

LANG_COL = "Language (Malayalam/English/Manglish)"


# ----------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------
def score(pairs: List[Dict[str, str]]) -> Dict[str, Any]:
    """Corpus-level CER/WER (total edits / total reference length) plus per-meme medians."""
    c_err = c_len = w_err = w_len = 0
    per_cer = []
    for p in pairs:
        gt, hyp = normalize_text(p["gt"]), normalize_text(p["hyp"])
        ce = levenshtein(gt, hyp)
        we = levenshtein(gt.split(), hyp.split())
        c_err += ce; c_len += len(gt)
        w_err += we; w_len += len(gt.split())
        per_cer.append(ce / max(len(gt), 1))
    per_cer.sort()
    n = len(per_cer)
    cer = c_err / max(c_len, 1)
    wer = w_err / max(w_len, 1)
    return {
        "n": n,
        "cer": round(cer, 4),
        "wer": round(wer, 4),
        "char_accuracy": round(100 * max(0.0, 1 - cer), 2),
        "word_accuracy": round(100 * max(0.0, 1 - wer), 2),
        "median_meme_cer": round(per_cer[n // 2], 4) if n else 0.0,
        "memes_cer_below_0_1": sum(c < 0.1 for c in per_cer),
    }


def score_by_language(pairs: List[Dict[str, str]]) -> Dict[str, Any]:
    out = {"overall": score(pairs)}
    for lang in sorted({p["lang"] for p in pairs}):
        sub = [p for p in pairs if p["lang"] == lang]
        if len(sub) >= 3:
            out[lang] = score(sub)
    return out


# ----------------------------------------------------------------------
# OCR cache
# ----------------------------------------------------------------------
def load_cache(path: Path) -> Dict[str, Any]:
    if path.exists():
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {}


def fill_cache(ocr: MalayalamOCR, names: List[str], cache: Dict[str, Any], path: Path) -> None:
    missing = [n for n in names if n not in cache]
    if not missing:
        return
    print(f"[OCR] Running Surya on {len(missing)} uncached memes...")
    path.parent.mkdir(parents=True, exist_ok=True)
    for i, name in enumerate(tqdm(missing, desc="Surya OCR")):
        img_path = default_config.memes_400_dir / name
        try:
            img = Image.open(img_path).convert("RGB")
            lines = ocr.surya_raw_lines(img)
            cache[name] = {"size": list(img.size), "lines": lines or []}
        except Exception as e:
            print(f"[OCR] {name}: {e}")
            cache[name] = {"size": [1, 1], "lines": []}
        if (i + 1) % 25 == 0:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(cache, f, ensure_ascii=False)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False)


def make_pairs(rows, cache, cfg: OCRPostConfig, vocab=None, blocklist=None) -> List[Dict[str, str]]:
    pairs = []
    for name, gt, lang in rows:
        entry = cache.get(name, {"size": [1, 1], "lines": []})
        kept = filter_lines(entry["lines"], tuple(entry["size"]), cfg, blocklist=blocklist)
        hyp = " ".join(l["text"] for l in kept)
        if vocab is not None and cfg.vocab_max_distance > 0:
            hyp = vocab.correct(hyp, max_distance=cfg.vocab_max_distance, min_len=cfg.vocab_min_len)
        pairs.append({"name": name, "gt": gt, "hyp": hyp, "lang": lang})
    return pairs


def objective(s: Dict[str, Any]) -> float:
    return (s["cer"] + s["wer"]) / 2


# ----------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Benchmark and tune the app's OCR")
    parser.add_argument("--tune_samples", type=int, default=300, help="Training memes used for tuning")
    parser.add_argument("--no_tune", action="store_true", help="Only report the current config settings")
    parser.add_argument("--cache", type=str, default=str(default_config.data_dir / "processed" / "ocr_cache.json"))
    args = parser.parse_args()

    config = default_config
    train_df, test_df = training_split(config)
    to_rows = lambda df: [
        (str(r["Image_Filename"]), str(r["Meme_Text_Original"]), str(r.get(LANG_COL, "")))
        for _, r in df.iterrows() if str(r.get("Meme_Text_Original", "")).strip() not in ("", "nan")
    ]
    tune_df = train_df.sample(n=min(args.tune_samples, len(train_df)), random_state=config.seed + 1)
    tune_rows, test_rows = to_rows(tune_df), to_rows(test_df)
    print(f"[INFO] Tuning memes (train split): {len(tune_rows)} | Test memes: {len(test_rows)}")

    ocr = MalayalamOCR(languages=config.ocr_languages, tessdata_dir=config.tessdata_dir, engine="surya")
    cache_path = Path(args.cache)
    cache = load_cache(cache_path)
    t0 = time.time()
    fill_cache(ocr, [r[0] for r in (tune_rows if not args.no_tune else []) + test_rows], cache, cache_path)
    print(f"[OCR] Cache ready ({time.time() - t0:.0f}s)")

    baseline = OCRPostConfig(min_confidence=0.25)
    current = OCRPostConfig.from_config(config)
    full_vocab = VocabCorrector(train_df["Meme_Text_Original"].dropna().astype(str), max_distance=2)
    blocklist = load_blocklist(OCR_BLOCKLIST_PATH)
    chosen = current
    tuning_log = {}
    prev = config.results_dir / "ocr_evaluation.json"
    if args.no_tune and prev.exists():
        try:
            tuning_log = json.load(open(prev, encoding="utf-8")).get("tuning", {})
        except Exception:
            pass

    if not args.no_tune:
        # Vocabulary for tuning excludes the tuning memes themselves (no leakage)
        tune_names = {r[0] for r in tune_rows}
        vocab_texts = train_df[~train_df["Image_Filename"].astype(str).isin(tune_names)]["Meme_Text_Original"]
        tune_vocab = VocabCorrector(vocab_texts.dropna().astype(str), max_distance=2)

        # Blocklist learned from tuning memes' OCR vs their transcriptions
        blocklist = build_blocklist(
            {n: cache[n]["lines"] for n, _, _ in tune_rows}, {n: gt for n, gt, _ in tune_rows}
        )
        print(f"[TUNE] Learned {len(blocklist)} candidate watermark words")

        base_s = score(make_pairs(tune_rows, cache, baseline))
        print(f"[TUNE] Baseline on tuning memes: CER {base_s['cer']:.4f} WER {base_s['wer']:.4f}")

        # Stage 1: line filters
        best_cfg, best_s = baseline, base_s
        grid = itertools.product(
            [0.25, 0.4, 0.5, 0.6, 0.7],        # min_confidence
            [0.0, 0.3, 0.4, 0.5, 0.6],         # min_rel_height
            [0.0, 0.05, 0.08, 0.12],           # edge_margin
            [0.0, 0.5] if blocklist else [0.0],  # blocklist_share
        )
        for mc, rh, em, bs in tqdm(list(grid), desc="Tuning filters"):
            cfg = OCRPostConfig(min_confidence=mc, min_rel_height=rh, edge_margin=em, blocklist_share=bs)
            s = score(make_pairs(tune_rows, cache, cfg, blocklist=blocklist))
            if objective(s) < objective(best_s) - 1e-6:
                best_cfg, best_s = cfg, s
        print(f"[TUNE] Best filters: {best_cfg.to_dict()} -> CER {best_s['cer']:.4f} WER {best_s['wer']:.4f}")

        # Stage 2: vocabulary correction on top of the best filters
        filt_cfg, filt_s = best_cfg, best_s
        for dist, min_len in itertools.product([1, 2], [3, 4, 5, 6]):
            cfg = OCRPostConfig(**{**filt_cfg.to_dict(), "vocab_max_distance": dist, "vocab_min_len": min_len})
            s = score(make_pairs(tune_rows, cache, cfg, vocab=tune_vocab, blocklist=blocklist))
            print(f"  vocab dist={dist} min_len={min_len}: CER {s['cer']:.4f} WER {s['wer']:.4f}")
            if objective(s) < objective(best_s) - 1e-6:
                best_cfg, best_s = cfg, s
        chosen = best_cfg
        tuning_log = {
            "tuning_memes": len(tune_rows),
            "baseline": base_s,
            "filters_only": {"settings": filt_cfg.to_dict(), "scores": filt_s},
            "chosen": {"settings": chosen.to_dict(), "scores": best_s},
        }
        print(f"[TUNE] Chosen: {chosen.to_dict()} -> CER {best_s['cer']:.4f} WER {best_s['wer']:.4f}")

    # ---------------- Final report on the held-out test memes ----------------
    used_blocklist = blocklist if chosen.blocklist_share > 0 else set()
    test_base = make_pairs(test_rows, cache, baseline)
    test_new = make_pairs(test_rows, cache, chosen, vocab=full_vocab, blocklist=used_blocklist)
    base_scores, new_scores = score_by_language(test_base), score_by_language(test_new)

    print("\n================ TEST SET (held out) ================")
    print(f"{'':<12}{'baseline CER':>14}{'new CER':>10}{'baseline WER':>14}{'new WER':>10}{'n':>6}")
    for k in new_scores:
        b, n = base_scores[k], new_scores[k]
        print(f"{k:<12}{b['cer']:>14.4f}{n['cer']:>10.4f}{b['wer']:>14.4f}{n['wer']:>10.4f}{n['n']:>6}")

    # Biggest wins / losses for inspection
    deltas = []
    for b, n in zip(test_base, test_new):
        gt = normalize_text(b["gt"])
        cb = levenshtein(gt, normalize_text(b["hyp"])) / max(len(gt), 1)
        cn = levenshtein(gt, normalize_text(n["hyp"])) / max(len(gt), 1)
        deltas.append((cn - cb, b, n))
    deltas.sort(key=lambda d: d[0])
    examples = [
        {"image": b["name"], "cer_change": round(d, 3), "reference": b["gt"], "before": b["hyp"], "after": n["hyp"]}
        for d, b, n in deltas[:3] + deltas[-2:]
    ]

    result = {
        "engine": "Surya OCR 0.17 + line filtering + vocabulary correction",
        "reference_text": "Meme_Text_Original (human transcription); case and whitespace ignored",
        "metric_notes": "Corpus-level CER/WER = total edit distance / total reference length. "
                        "Accuracy = 100 * (1 - error rate), floored at 0.",
        "test_memes": len(test_rows),
        "settings": chosen.to_dict(),
        "test_baseline": base_scores,
        "test_after_postprocessing": new_scores,
        "tuning": tuning_log,
        "examples": examples,
    }
    out = config.results_dir / "ocr_evaluation.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"\n[*] Saved {out}")
    if used_blocklist and not args.no_tune:
        with open(OCR_BLOCKLIST_PATH, "w", encoding="utf-8") as f:
            json.dump({"words": sorted(used_blocklist)}, f, indent=1, ensure_ascii=False)
        print(f"[*] Saved {len(used_blocklist)} watermark words to {OCR_BLOCKLIST_PATH}")
    print("[*] To use these settings in the app, copy them into the ocr_* fields of utils/config.py")


if __name__ == "__main__":
    main()
