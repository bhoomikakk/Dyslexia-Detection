"""
Phase 5: Deep Learning Handwriting Inference Module.

Loads the trained Keras models once at application startup and provides
character-level screening inference + suitability checks to complement
traditional OpenCV + RapidOCR handwriting analysis.

Models:
1. models/handwriting_dyslexia_model.keras (Binary: Non-Dyslexia vs Dyslexia-associated character morphology)
2. models/letter_pattern_model.keras (3-class: Normal / Reversal / Corrected)
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import numpy as np

try:
    import tensorflow as tf
except ImportError:  # pragma: no cover
    tf = None  # type: ignore[assignment]

from ml.prepare_datasets import (
    DYSLEXIA_IMG_SIZE,
    GAMBO_CLASSES,
    GAMBO_IMG_SIZE,
    preprocess_dyslexia_character,
    preprocess_gambo_character,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = REPO_ROOT / "models"
DYSLEXIA_MODEL_PATH = MODELS_DIR / "handwriting_dyslexia_model.keras"
PATTERN_MODEL_PATH = MODELS_DIR / "letter_pattern_model.keras"
METRICS_JSON_PATH = MODELS_DIR / "training_metrics.json"

MIN_SUITABLE_CROPS = 4
MAX_CROPS_PER_SAMPLE = 36

_LOCK = threading.Lock()
_LOADED = False
_DYSLEXIA_MODEL: Any = None
_PATTERN_MODEL: Any = None
_TRAINING_METRICS: dict[str, Any] | None = None


def preload_models(force: bool = False) -> dict[str, Any]:
    """Load both trained Keras models and training evaluation metadata once."""
    global _LOADED, _DYSLEXIA_MODEL, _PATTERN_MODEL, _TRAINING_METRICS
    with _LOCK:
        if _LOADED and not force:
            return get_model_status()

        if tf is not None:
            if DYSLEXIA_MODEL_PATH.exists():
                _DYSLEXIA_MODEL = tf.keras.models.load_model(DYSLEXIA_MODEL_PATH, compile=False)
            if PATTERN_MODEL_PATH.exists():
                _PATTERN_MODEL = tf.keras.models.load_model(PATTERN_MODEL_PATH, compile=False)

        if METRICS_JSON_PATH.exists():
            try:
                _TRAINING_METRICS = json.loads(METRICS_JSON_PATH.read_text(encoding="utf-8"))
            except Exception:
                _TRAINING_METRICS = None

        _LOADED = True
        return get_model_status()


def get_model_status() -> dict[str, Any]:
    return {
        "tensorflow_available": tf is not None,
        "dyslexia_model_loaded": _DYSLEXIA_MODEL is not None,
        "letter_pattern_model_loaded": _PATTERN_MODEL is not None,
        "metrics_loaded": _TRAINING_METRICS is not None,
    }


def get_model_evaluation_summary() -> dict[str, Any] | None:
    """Return compact held-out test metrics and dataset limitations from training_metrics.json."""
    if not _LOADED:
        preload_models()
    if not _TRAINING_METRICS:
        return None

    dys = _TRAINING_METRICS.get("dyslexia_classifier", {})
    pat = _TRAINING_METRICS.get("letter_pattern_classifier", {})
    return {
        "dyslexia_classifier": {
            "architecture": dys.get("selected_architecture"),
            "dataset": dys.get("dataset"),
            "split_sizes": dys.get("split_sizes"),
            "test_metrics": dys.get("test_metrics"),
            "limitation_note": dys.get("limitation_note"),
        },
        "letter_pattern_classifier": {
            "architecture": pat.get("selected_architecture"),
            "dataset": pat.get("dataset"),
            "classes": pat.get("classes"),
            "split_sizes": pat.get("split_sizes"),
            "test_metrics": pat.get("test_metrics"),
            "limitation_note": pat.get("limitation_note"),
        },
        "educational_notice": _TRAINING_METRICS.get("educational_notice"),
    }


def _select_character_crops(
    rgb: np.ndarray,
    glyphs: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Filter isolated character-like bounding boxes suitable for character-level CNNs."""
    h_img, w_img = rgb.shape[:2]
    suitable: list[dict[str, Any]] = []

    for g in glyphs:
        w, h = int(g["w"]), int(g["h"])
        if w < 8 or h < 10:
            continue
        aspect = w / float(h)
        # Skip fused multi-character strings or flat horizontal fragments
        if not (0.18 <= aspect <= 2.4):
            continue
        if g["area"] < 25:
            continue

        pad = max(4, int(round(max(w, h) * 0.18)))
        x1 = max(0, int(g["x"]) - pad)
        y1 = max(0, int(g["y"]) - pad)
        x2 = min(w_img, int(g["x"]) + w + pad)
        y2 = min(h_img, int(g["y"]) + h + pad)
        crop_rgb = rgb[y1:y2, x1:x2]
        if crop_rgb.size == 0:
            continue

        suitable.append(
            {
                "x": int(g["x"]),
                "y": int(g["y"]),
                "w": w,
                "h": h,
                "crop_bgr": cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR),
            }
        )

    if len(suitable) > MAX_CROPS_PER_SAMPLE:
        step = len(suitable) / float(MAX_CROPS_PER_SAMPLE)
        suitable = [suitable[int(i * step)] for i in range(MAX_CROPS_PER_SAMPLE)]

    return suitable


def run_dl_handwriting_inference(
    rgb: np.ndarray,
    glyphs: list[dict[str, Any]],
    prep: dict[str, Any],
) -> dict[str, Any]:
    """
    Segment character crops, verify input suitability, run trained Deep Learning models,
    and return aggregated screening observations alongside calibration & limitation context.
    """
    if not _LOADED:
        preload_models()

    if _DYSLEXIA_MODEL is None and _PATTERN_MODEL is None:
        return {
            "available": False,
            "status": "models_unavailable",
            "message": "Trained Deep Learning models are not currently loaded on the server. Rule-based CV/OCR analysis was used.",
            "dl_screening": None,
            "letter_pattern_analysis": None,
            "model_evaluation": get_model_evaluation_summary(),
        }

    sharpness = float(prep.get("sharpness", 0.0))
    contrast = float(prep.get("contrast", 0.0))
    crops = _select_character_crops(rgb, glyphs)

    if len(crops) < MIN_SUITABLE_CROPS or sharpness < 12.0 or contrast < 18.0:
        reason_parts = []
        if len(crops) < MIN_SUITABLE_CROPS:
            reason_parts.append(
                f"only {len(crops)} isolated character shape(s) could be cleanly segmented (minimum {MIN_SUITABLE_CROPS} needed)"
            )
        if sharpness < 12.0:
            reason_parts.append("image sharpness is too low")
        if contrast < 18.0:
            reason_parts.append("ink-to-paper contrast is too low")

        msg = (
            "Insufficient or unsuitable input for the Deep Learning character classifiers: "
            + "; ".join(reason_parts)
            + ". Please upload a sharper, well-lit image with separated handwritten characters instead of relying on a misleading model output."
        )
        return {
            "available": True,
            "status": "insufficient_data",
            "suitable_character_count": len(crops),
            "message": msg,
            "dl_screening": {
                "status": "insufficient_data",
                "label": "Insufficient Data for DL Screening",
                "summary": msg,
                "characters_analyzed": len(crops),
                "confidence_supported": False,
            },
            "letter_pattern_analysis": {
                "status": "insufficient_data",
                "dominant_pattern": "Insufficient Data",
                "summary": msg,
                "characters_analyzed": len(crops),
                "distribution": {},
            },
            "model_evaluation": get_model_evaluation_summary(),
        }

    dl_screening: dict[str, Any] | None = None
    letter_pattern_analysis: dict[str, Any] | None = None

    # 1. Binary Dyslexia Screening Model (trained on Multilingual Dyslexia dataset)
    if _DYSLEXIA_MODEL is not None:
        dys_batch = np.stack(
            [preprocess_dyslexia_character(c["crop_bgr"], target_size=DYSLEXIA_IMG_SIZE) for c in crops],
            axis=0,
        )
        dys_probs = _DYSLEXIA_MODEL.predict(dys_batch, batch_size=32, verbose=0).reshape(-1)
        mean_prob = float(np.mean(dys_probs))
        median_prob = float(np.median(dys_probs))
        std_prob = float(np.std(dys_probs))
        elevated_count = int(np.sum(dys_probs >= 0.55))
        elevated_pct = round((elevated_count / len(dys_probs)) * 100.0, 1)

        # Check whether held-out test ROC-AUC supports calibrated confidence reporting
        eval_auc = None
        if _TRAINING_METRICS:
            eval_auc = (
                _TRAINING_METRICS.get("dyslexia_classifier", {})
                .get("test_metrics", {})
                .get("roc_auc")
            )
        confidence_supported = bool(eval_auc is not None and float(eval_auc) >= 0.68 and len(crops) >= 6)

        if mean_prob >= 0.62 and elevated_count / len(dys_probs) >= 0.45:
            dl_status = "elevated_pattern"
            dl_label = "Elevated Dyslexia-Associated Character Patterns"
            dl_summary = (
                f"Across {len(crops)} segmented character regions, {elevated_pct}% showed visual morphology patterns "
                f"closer to the dyslexia-labelled training set (mean score {mean_prob:.2f}). This is an educational "
                "screening observation only, not a diagnosis."
            )
        elif mean_prob >= 0.42:
            dl_status = "mixed_pattern"
            dl_label = "Mixed / Borderline Character Patterns"
            dl_summary = (
                f"Segmented characters ({len(crops)} analyzed) showed mixed visual similarity between both training groups "
                f"(mean score {mean_prob:.2f}). Review together with the OpenCV spacing/alignment indicators."
            )
        else:
            dl_status = "typical_pattern"
            dl_label = "Typical Character Morphology Pattern"
            dl_summary = (
                f"Across {len(crops)} segmented character regions, visual stroke morphology aligned primarily with "
                f"non-dyslexia training samples (mean score {mean_prob:.2f})."
            )

        confidence_note = (
            f"Sample-level dispersion ±{std_prob:.2f}; model trained on isolated character images (held-out ROC-AUC {eval_auc}). "
            "Domain differences (multi-word cropping, paper type, writing age) mean probabilities should be interpreted cautiously."
            if confidence_supported
            else "Confidence is marked uncalibrated because either fewer than 6 isolated characters were segmented or held-out model calibration is limited for full-page uploads."
        )

        dl_screening = {
            "status": dl_status,
            "label": dl_label,
            "summary": dl_summary,
            "characters_analyzed": len(crops),
            "mean_probability": round(mean_prob, 4),
            "median_probability": round(median_prob, 4),
            "probability_std": round(std_prob, 4),
            "elevated_character_pct": elevated_pct,
            "confidence_supported": confidence_supported,
            "confidence_score": round(max(mean_prob, 1.0 - mean_prob) * 100.0, 1) if confidence_supported else None,
            "confidence_note": confidence_note,
        }

    # 2. 3-Class Letter-Pattern Classifier (Gambo: Normal / Reversal / Corrected)
    if _PATTERN_MODEL is not None:
        pat_batch = np.stack(
            [
                preprocess_gambo_character(c["crop_bgr"], target_size=GAMBO_IMG_SIZE, invert_dark_ink=True)
                for c in crops
            ],
            axis=0,
        )
        pat_probs = _PATTERN_MODEL.predict(pat_batch, batch_size=32, verbose=0)
        pred_indices = np.argmax(pat_probs, axis=1)
        mean_class_probs = np.mean(pat_probs, axis=0)

        counts = {cls_name: int(np.sum(pred_indices == idx)) for idx, cls_name in enumerate(GAMBO_CLASSES)}
        total = len(crops)
        pcts = {cls_name: round((counts[cls_name] / total) * 100.0, 1) for cls_name in GAMBO_CLASSES}
        mean_probs_dict = {cls_name: round(float(mean_class_probs[idx]), 4) for idx, cls_name in enumerate(GAMBO_CLASSES)}

        reversal_pct = pcts.get("Reversal", 0.0)
        corrected_pct = pcts.get("Corrected", 0.0)
        normal_pct = pcts.get("Normal", 0.0)

        dominant_cls = max(GAMBO_CLASSES, key=lambda name: counts[name])
        reversal_regions = [
            {"x": crops[i]["x"], "y": crops[i]["y"], "w": crops[i]["w"], "h": crops[i]["h"], "confidence": round(float(pat_probs[i][1]), 2)}
            for i in range(total)
            if pred_indices[i] == 1 and pat_probs[i][1] >= 0.55
        ][:8]

        if reversal_pct >= 25.0:
            pat_status = "notable_reversal_cues"
            pat_summary = (
                f"The Gambo letter-pattern model classified {normal_pct}% of cropped letters as Normal, "
                f"{reversal_pct}% as Reversal-like, and {corrected_pct}% as Corrected/overwritten. "
                "Individual reversal patterns are common in developing writers and do NOT prove dyslexia."
            )
        elif reversal_pct >= 12.0 or corrected_pct >= 20.0:
            pat_status = "mild_pattern_cues"
            pat_summary = (
                f"Most cropped characters matched Normal ({normal_pct}%), with {reversal_pct}% Reversal-like "
                f"and {corrected_pct}% Corrected stroke patterns observed."
            )
        else:
            pat_status = "mostly_normal"
            pat_summary = (
                f"Segmented characters predominantly matched Normal stroke orientation ({normal_pct}%), "
                f"with {reversal_pct}% Reversal-like and {corrected_pct}% Corrected shapes."
            )

        letter_pattern_analysis = {
            "status": pat_status,
            "dominant_pattern": dominant_cls,
            "summary": pat_summary,
            "characters_analyzed": total,
            "counts": counts,
            "distribution_pct": pcts,
            "mean_probabilities": mean_probs_dict,
            "highlighted_reversal_regions": reversal_regions,
            "note": "Letter-pattern classification evaluates isolated character stroke orientation only and is separate from dyslexia screening.",
        }

    return {
        "available": True,
        "status": "ok",
        "suitable_character_count": len(crops),
        "message": f"Successfully analyzed {len(crops)} segmented character regions with trained Deep Learning models.",
        "dl_screening": dl_screening,
        "letter_pattern_analysis": letter_pattern_analysis,
        "model_evaluation": get_model_evaluation_summary(),
    }
