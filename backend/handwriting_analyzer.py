"""
Handwriting Analysis Module for Educational Dyslexia Screening.

Uses OpenCV image processing, geometric/morphological feature extraction,
and RapidOCR text recognition to evaluate handwriting samples across seven
observational dimensions.

IMPORTANT: This module provides educational screening observations only and
must never be used as a medical or clinical diagnosis of dyslexia.
"""

from __future__ import annotations

import base64
import io
import os
import re
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from ml.inference import run_dl_handwriting_inference

try:
    from rapidocr_onnxruntime import RapidOCR
except ImportError:  # pragma: no cover - optional runtime safeguard
    RapidOCR = None  # type: ignore[assignment]


ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}
ALLOWED_MIME_TYPES = {"image/jpeg", "image/jpg", "image/png", "image/pjpeg"}
MAX_FILE_BYTES = 10 * 1024 * 1024  # 10 MB
MIN_IMAGE_DIM = 120
MAX_PROCESS_DIM = 1600

DISCLAIMER_TEXT = (
    "Educational Screening Notice: Handwriting characteristics alone do not prove or "
    "diagnose dyslexia. Variations such as uneven spacing, baseline drift, or occasional "
    "letter reversals can appear in many developing writers. A formal diagnosis requires a "
    "comprehensive evaluation by a qualified educational psychologist or specialist."
)

_OCR_ENGINE: Any = None


class ImageValidationError(ValueError):
    """Raised when an uploaded image fails format, size, or content validation."""


def _get_ocr_engine() -> Any:
    """Lazily initialize and reuse the RapidOCR engine."""
    global _OCR_ENGINE
    if _OCR_ENGINE is None and RapidOCR is not None:
        _OCR_ENGINE = RapidOCR()
    return _OCR_ENGINE


def _clamp(value: float, low: float = 0.0, high: float = 100.0) -> float:
    return float(max(low, min(high, value)))


def _status_from_score(score: float) -> str:
    if score >= 75:
        return "typical"
    if score >= 50:
        return "mild_variation"
    return "notable_variation"


def _status_label(status: str) -> str:
    return {
        "typical": "Typical Range",
        "mild_variation": "Mild Variation",
        "notable_variation": "Notable Pattern",
    }.get(status, "Observed")


def validate_and_decode_image(
    file_bytes: bytes,
    filename: str | None = None,
    mimetype: str | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Validate file format (JPG/JPEG/PNG), size, and integrity, then decode to RGB.
    """
    if not file_bytes:
        raise ImageValidationError("Uploaded file is empty. Please choose a valid handwriting image.")

    if len(file_bytes) > MAX_FILE_BYTES:
        raise ImageValidationError("Image exceeds the 10 MB size limit. Please upload a smaller JPG or PNG.")

    if filename:
        ext = os.path.splitext(filename)[1].lower().lstrip(".")
        if ext not in ALLOWED_EXTENSIONS:
            raise ImageValidationError("Unsupported file format. Please upload a JPG, JPEG, or PNG image.")

    if mimetype and mimetype.lower() not in ALLOWED_MIME_TYPES and not mimetype.lower().startswith("image/"):
        raise ImageValidationError("Invalid file type. Only JPG, JPEG, and PNG images are accepted.")

    try:
        with Image.open(io.BytesIO(file_bytes)) as img:
            img.verify()
        with Image.open(io.BytesIO(file_bytes)) as img:
            pil_format = (img.format or "").upper()
            if pil_format not in {"JPEG", "JPG", "PNG"}:
                raise ImageValidationError("Image content must be JPG, JPEG, or PNG.")
            img = ImageOps.exif_transpose(img).convert("RGB")
            orig_w, orig_h = img.size
    except ImageValidationError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageValidationError("Could not read the image file. Please try another JPG or PNG.") from exc

    if orig_w < MIN_IMAGE_DIM or orig_h < MIN_IMAGE_DIM:
        raise ImageValidationError(
            f"Image resolution ({orig_w}x{orig_h}) is too small. Please upload a clearer photo at least {MIN_IMAGE_DIM}x{MIN_IMAGE_DIM} pixels."
        )

    rgb = np.array(img, dtype=np.uint8)
    scale = 1.0
    max_side = max(orig_w, orig_h)
    if max_side > MAX_PROCESS_DIM:
        scale = MAX_PROCESS_DIM / float(max_side)
        new_w = max(MIN_IMAGE_DIM, int(round(orig_w * scale)))
        new_h = max(MIN_IMAGE_DIM, int(round(orig_h * scale)))
        rgb = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)

    meta = {
        "original_width": orig_w,
        "original_height": orig_h,
        "processed_width": int(rgb.shape[1]),
        "processed_height": int(rgb.shape[0]),
        "format": pil_format,
    }
    return rgb, meta


def _preprocess_ink_mask(rgb: np.ndarray) -> dict[str, Any]:
    """
    Convert image to a clean binary ink mask (255 = handwriting ink, 0 = paper),
    handle uneven lighting, and suppress horizontal ruled notebook lines.
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape

    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    p5, p95 = np.percentile(gray, [5, 95])
    contrast = float(p95 - p5)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    blurred = cv2.GaussianBlur(enhanced, (3, 3), 0)

    block_size = max(21, int(min(h, w) * 0.045) | 1)
    if block_size % 2 == 0:
        block_size += 1
    block_size = min(block_size, 65)

    adaptive = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        block_size,
        11,
    )

    _, otsu = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    otsu_ratio = float(np.count_nonzero(otsu)) / float(h * w)
    if 0.004 <= otsu_ratio <= 0.35:
        ink = cv2.bitwise_and(adaptive, cv2.dilate(otsu, np.ones((3, 3), np.uint8)))
    else:
        ink = adaptive

    # Suppress long horizontal ruled notebook lines while preserving letter crossbars.
    horiz_len = max(45, w // 10)
    horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (horiz_len, 1))
    horiz_lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, horiz_kernel)
    if np.count_nonzero(horiz_lines) > 0:
        vert_strokes = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 5)))
        vert_protect = cv2.dilate(vert_strokes, np.ones((3, 3), np.uint8))
        removable_lines = cv2.bitwise_and(horiz_lines, cv2.bitwise_not(vert_protect))
        ink = cv2.bitwise_and(ink, cv2.bitwise_not(removable_lines))

    # Remove single-pixel speckles while preserving punctuation and thin strokes.
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    ink_ratio = float(np.count_nonzero(ink)) / float(h * w)
    if ink_ratio < 0.0015:
        raise ImageValidationError(
            "Very little handwriting was detected. Please upload a clearer, well-lit photo of handwritten text on plain or lined paper."
        )
    if ink_ratio > 0.72:
        raise ImageValidationError(
            "The image appears too dark or heavily shadowed to separate handwriting from the background. Please retake in even lighting."
        )

    ink_pixels = gray[ink > 0]
    paper_pixels = gray[ink == 0]
    if len(ink_pixels) > 0 and len(paper_pixels) > 0:
        contrast = float(abs(np.median(paper_pixels) - np.median(ink_pixels)))

    return {
        "gray": gray,
        "ink": ink,
        "sharpness": sharpness,
        "contrast": contrast,
        "ink_ratio": ink_ratio,
    }


def _run_ocr(rgb: np.ndarray) -> dict[str, Any]:
    """Run RapidOCR on the preprocessed image to capture recognized text and confidence."""
    engine = _get_ocr_engine()
    if engine is None:
        return {
            "available": False,
            "lines": [],
            "recognized_text": "",
            "avg_confidence": 0.0,
            "word_count": 0,
        }

    try:
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        result, _ = engine(bgr)
    except Exception:
        result = None

    lines: list[dict[str, Any]] = []
    confidences: list[float] = []
    texts: list[str] = []

    if result:
        for item in result:
            if not item or len(item) < 3:
                continue
            box_pts, text, conf = item[0], str(item[1]).strip(), float(item[2])
            if not text:
                continue
            xs = [float(p[0]) for p in box_pts]
            ys = [float(p[1]) for p in box_pts]
            lines.append(
                {
                    "text": text,
                    "confidence": round(conf, 4),
                    "x": int(round(min(xs))),
                    "y": int(round(min(ys))),
                    "w": int(round(max(xs) - min(xs))),
                    "h": int(round(max(ys) - min(ys))),
                }
            )
            confidences.append(conf)
            texts.append(text)

    recognized_text = " ".join(texts).strip()
    word_count = len([tok for tok in re.split(r"\s+", recognized_text) if tok])
    avg_confidence = float(np.mean(confidences)) if confidences else 0.0

    return {
        "available": True,
        "lines": lines,
        "recognized_text": recognized_text,
        "avg_confidence": avg_confidence,
        "word_count": word_count,
    }


def _extract_glyphs_and_lines(ink: np.ndarray) -> dict[str, Any]:
    """
    Segment connected components into character-like glyphs and group them into lines.
    """
    h, w = ink.shape
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(ink, connectivity=8)

    raw_components: list[dict[str, Any]] = []
    micro_fragments = 0

    for idx in range(1, num_labels):
        x = int(stats[idx, cv2.CC_STAT_LEFT])
        y = int(stats[idx, cv2.CC_STAT_TOP])
        cw = int(stats[idx, cv2.CC_STAT_WIDTH])
        ch = int(stats[idx, cv2.CC_STAT_HEIGHT])
        area = int(stats[idx, cv2.CC_STAT_AREA])

        # Skip giant page borders or tiny noise
        if cw > w * 0.65 or ch > h * 0.55:
            continue
        if area < 6:
            continue
        if area < 18 or (cw < 4 and ch < 6):
            micro_fragments += 1
            continue

        raw_components.append(
            {
                "x": x,
                "y": y,
                "w": cw,
                "h": ch,
                "area": area,
                "cx": float(centroids[idx][0]),
                "cy": float(centroids[idx][1]),
                "label_id": idx,
            }
        )

    if len(raw_components) < 4:
        raise ImageValidationError(
            "Too few letter shapes were detected for a reliable handwriting analysis. "
            "Please upload an image with at least a short handwritten phrase or sentence."
        )

    # Merge vertically aligned pieces (e.g., i/j dots, split strokes) into unified glyph boxes.
    raw_components.sort(key=lambda c: c["x"])
    merged: list[dict[str, Any]] = []
    used = [False] * len(raw_components)

    for i, base in enumerate(raw_components):
        if used[i]:
            continue
        used[i] = True
        gx1, gy1 = base["x"], base["y"]
        gx2, gy2 = base["x"] + base["w"], base["y"] + base["h"]
        total_area = base["area"]
        parts = 1

        for j in range(i + 1, len(raw_components)):
            if used[j]:
                continue
            cand = raw_components[j]
            if cand["x"] > gx2 + 4:
                break
            overlap_x = min(gx2, cand["x"] + cand["w"]) - max(gx1, cand["x"])
            min_w = max(1, min(gx2 - gx1, cand["w"]))
            vert_gap = max(cand["y"] - gy2, gy1 - (cand["y"] + cand["h"]))
            max_h = max(gy2 - gy1, cand["h"])

            if overlap_x / min_w >= 0.35 and vert_gap <= max(10, int(max_h * 0.65)):
                used[j] = True
                gx1 = min(gx1, cand["x"])
                gy1 = min(gy1, cand["y"])
                gx2 = max(gx2, cand["x"] + cand["w"])
                gy2 = max(gy2, cand["y"] + cand["h"])
                total_area += cand["area"]
                parts += 1

        gw = gx2 - gx1
        gh = gy2 - gy1
        # Filter residual punctuation-only dots if isolated and tiny
        if gw * gh < 25:
            micro_fragments += 1
            continue

        merged.append(
            {
                "x": gx1,
                "y": gy1,
                "w": gw,
                "h": gh,
                "area": total_area,
                "cx": gx1 + gw / 2.0,
                "cy": gy1 + gh / 2.0,
                "bottom": gy2,
                "parts": parts,
            }
        )

    if len(merged) < 4:
        raise ImageValidationError(
            "Unable to isolate enough handwritten characters. Try cropping closer to the writing."
        )

    median_h = float(np.median([g["h"] for g in merged]))
    median_w = float(np.median([g["w"] for g in merged]))

    # Group glyphs into reading lines based on vertical centers and vertical span overlap.
    by_y = sorted(merged, key=lambda g: g["cy"])
    lines: list[list[dict[str, Any]]] = []
    line_thresh = max(18.0, median_h * 1.05)

    for g in by_y:
        placed = False
        for line in lines:
            line_cy = float(np.median([item["cy"] for item in line]))
            line_top = float(np.median([item["y"] for item in line]))
            line_bot = float(np.median([item["bottom"] for item in line]))
            overlap_y = min(g["bottom"], line_bot) - max(g["y"], line_top)
            if abs(g["cy"] - line_cy) <= line_thresh or overlap_y >= max(4.0, median_h * 0.25):
                line.append(g)
                placed = True
                break
        if not placed:
            lines.append([g])

    # Sort lines top-to-bottom and glyphs within each line left-to-right.
    lines.sort(key=lambda line: float(np.median([g["cy"] for g in line])))
    for idx, line in enumerate(lines):
        line.sort(key=lambda g: g["x"])
        for g in line:
            g["line_index"] = idx

    return {
        "glyphs": merged,
        "lines": lines,
        "median_h": median_h,
        "median_w": median_w,
        "micro_fragments": micro_fragments,
        "labels": labels,
    }


def _analyze_letter_formation(ink: np.ndarray, glyphs: list[dict[str, Any]]) -> dict[str, Any]:
    """Evaluate contour solidity, stroke-width consistency, and shape regularity."""
    solidities: list[float] = []
    circularities: list[float] = []
    aspect_ratios: list[float] = []
    stroke_cvs: list[float] = []
    flagged_boxes: list[dict[str, Any]] = []

    for g in glyphs:
        roi = ink[g["y"] : g["y"] + g["h"], g["x"] : g["x"] + g["w"]]
        contours, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        largest = max(contours, key=cv2.contourArea)
        c_area = float(cv2.contourArea(largest))
        hull_area = float(cv2.contourArea(cv2.convexHull(largest)))
        perim = float(cv2.arcLength(largest, True))

        solidity = c_area / hull_area if hull_area > 0 else 0.0
        circularity = (4.0 * np.pi * c_area / (perim * perim)) if perim > 0 else 0.0
        aspect = g["w"] / max(1.0, float(g["h"]))

        solidities.append(solidity)
        circularities.append(circularity)
        aspect_ratios.append(aspect)

        dist = cv2.distanceTransform(roi, cv2.DIST_L2, 3)
        ink_dists = dist[roi > 0]
        if len(ink_dists) >= 8 and float(np.mean(ink_dists)) > 0:
            stroke_cv = float(np.std(ink_dists) / np.mean(ink_dists))
            stroke_cvs.append(stroke_cv)

        if solidity < 0.36 or aspect > 3.2:
            flagged_boxes.append(
                {"x": g["x"], "y": g["y"], "w": g["w"], "h": g["h"], "reason": "Irregular shape or broad/merged stroke"}
            )

    mean_solidity = float(np.mean(solidities)) if solidities else 0.6
    solidity_std = float(np.std(solidities)) if solidities else 0.1
    mean_stroke_cv = float(np.mean(stroke_cvs)) if stroke_cvs else 0.45
    irregular_ratio = len(flagged_boxes) / max(1, len(glyphs))

    # Score combines shape stability and stroke consistency
    penalty = (
        max(0.0, (0.55 - mean_solidity) * 85.0)
        + max(0.0, (solidity_std - 0.15) * 110.0)
        + max(0.0, (mean_stroke_cv - 0.50) * 55.0)
        + irregular_ratio * 65.0
    )
    score = _clamp(94.0 - penalty)
    status = _status_from_score(score)

    if status == "typical":
        summary = "Letter shapes and stroke thickness look reasonably consistent across the sample."
    elif status == "mild_variation":
        summary = "Some letters show uneven stroke pressure, open loops, or mixed contour shapes."
    else:
        summary = "Noticeable variation in letter formation, contour completeness, or merged strokes was observed."

    return {
        "id": "letter_formation",
        "title": "Letter Formation & Shape Consistency",
        "status": status,
        "status_label": _status_label(status),
        "score": round(score, 1),
        "summary": summary,
        "metrics": {
            "mean_solidity": round(mean_solidity, 3),
            "stroke_width_variation": round(mean_stroke_cv, 3),
            "irregular_shape_pct": round(irregular_ratio * 100, 1),
        },
        "flagged_boxes": flagged_boxes[:12],
    }


def _analyze_reversals(
    ink: np.ndarray,
    glyphs: list[dict[str, Any]],
    median_h: float,
    ocr_data: dict[str, Any],
) -> dict[str, Any]:
    """
    Screen for potential letter-reversal cues (such as b/d or p/q confusion).
    Distinguishes normal presence of both b/p and d/q letters from ambiguous,
    low-confidence, or mirror-confused segments.
    """
    candidates: list[dict[str, Any]] = []
    ocr_lines = ocr_data.get("lines", [])

    def _inside_high_conf_ocr(g: dict[str, Any]) -> bool:
        cx, cy = g["cx"], g["cy"]
        for line in ocr_lines:
            if (
                line["x"] - 4 <= cx <= line["x"] + line["w"] + 4
                and line["y"] - 4 <= cy <= line["y"] + line["h"] + 4
                and line["confidence"] >= 0.80
            ):
                return True
        return False

    high_mirror_unconfirmed = 0
    for g in glyphs:
        aspect = g["w"] / max(1.0, float(g["h"]))
        if not (0.32 <= aspect <= 1.25 and g["h"] >= median_h * 0.78 and g["w"] >= 8):
            continue

        roi = ink[g["y"] : g["y"] + g["h"], g["x"] : g["x"] + g["w"]]
        rh, rw = roi.shape
        if rh < 10 or rw < 8:
            continue

        third_w = max(2, rw // 3)
        left_col_fill = float(np.mean(np.max(roi[:, :third_w] > 0, axis=1)))
        right_col_fill = float(np.mean(np.max(roi[:, -third_w:] > 0, axis=1)))

        flipped = cv2.flip(roi, 1)
        union = np.count_nonzero(cv2.bitwise_or(roi, flipped))
        inter = np.count_nonzero(cv2.bitwise_and(roi, flipped))
        mirror_iou = (inter / union) if union > 0 else 0.0

        orientation_diff = left_col_fill - right_col_fill
        is_confirmed = _inside_high_conf_ocr(g)

        if abs(orientation_diff) > 0.18:
            orientation = "left-stem (b/p-like)" if orientation_diff > 0 else "right-stem (d/q-like)"
            candidates.append(
                {
                    "x": g["x"],
                    "y": g["y"],
                    "w": g["w"],
                    "h": g["h"],
                    "orientation": orientation,
                    "mirror_iou": round(mirror_iou, 2),
                    "confirmed": is_confirmed,
                }
            )
            if not is_confirmed and mirror_iou > 0.58:
                high_mirror_unconfirmed += 1

    recognized_text = ocr_data.get("recognized_text", "").lower()
    bdpq_hits = len(re.findall(r"[bdpq]", recognized_text))
    low_conf_bdpq = sum(
        1
        for line in ocr_lines
        if any(ch in line["text"].lower() for ch in ("b", "d", "p", "q")) and line["confidence"] < 0.75
    )

    # Check if OCR text has suspicious standalone reversal tokens (e.g., unusual consonant clusters or 'b'/'d' singletons)
    unconfirmed_cands = [c for c in candidates if not c["confirmed"]]
    flagged_boxes: list[dict[str, Any]] = []
    if low_conf_bdpq > 0 or high_mirror_unconfirmed > 0:
        for cand in (unconfirmed_cands or candidates)[:8]:
            flagged_boxes.append(
                {
                    "x": cand["x"],
                    "y": cand["y"],
                    "w": cand["w"],
                    "h": cand["h"],
                    "reason": f"Ambiguous reversible-shape candidate ({cand['orientation']}) — check manually for b/d or p/q",
                }
            )

    penalty = low_conf_bdpq * 16.0 + min(high_mirror_unconfirmed, 4) * 8.0
    if not ocr_lines and len(unconfirmed_cands) >= 2:
        penalty += min(len(unconfirmed_cands), 4) * 6.0

    score = _clamp(96.0 - penalty)
    status = _status_from_score(score)

    if status == "typical":
        summary = "No strong visual reversal patterns (such as b/d or p/q confusion) stood out in this sample."
    elif status == "mild_variation":
        summary = (
            "A few tall or looped letters showed mirror-similar or ambiguous shapes (b/d or p/q candidates). "
            "Review the highlighted letters visually; occasional reversals are common in young writers."
        )
    else:
        summary = (
            "Several reversible-shape candidates and ambiguous OCR matches around b/d/p/q-style letters were flagged "
            "for educator review. Remember that reversals alone do not prove dyslexia."
        )

    return {
        "id": "letter_reversals",
        "title": "Letter Reversals (b/d, p/q Indicators)",
        "status": status,
        "status_label": _status_label(status),
        "score": round(score, 1),
        "summary": summary,
        "metrics": {
            "reversible_shape_candidates": len(candidates),
            "ocr_bdpq_occurrences": bdpq_hits,
            "low_conf_bdpq_segments": low_conf_bdpq,
        },
        "flagged_boxes": flagged_boxes,
    }


def _analyze_letter_spacing(lines: list[list[dict[str, Any]]], median_w: float) -> dict[str, Any]:
    """Measure consistency of horizontal gaps between letters inside words."""
    all_gaps: list[tuple[float, dict[str, Any], dict[str, Any]]] = []
    crowded_count = 0

    for line in lines:
        for idx in range(len(line) - 1):
            curr_g = line[idx]
            next_g = line[idx + 1]
            gap = float(next_g["x"] - (curr_g["x"] + curr_g["w"]))
            all_gaps.append((gap, curr_g, next_g))
            if gap <= -max(2.0, median_w * 0.15):
                crowded_count += 1

    positive_gaps = [g for g, _, _ in all_gaps if g > 0]
    if len(positive_gaps) < 3:
        return {
            "id": "letter_spacing",
            "title": "Irregular Spacing Between Letters",
            "status": "mild_variation",
            "status_label": _status_label("mild_variation"),
            "score": 70.0,
            "summary": "Not enough separated letter pairs were available to strongly measure letter-to-letter spacing.",
            "metrics": {"letter_gap_cv": 0.0, "crowded_pairs": crowded_count, "analyzed_gaps": len(all_gaps)},
            "flagged_boxes": [],
            "gap_markers": [],
        }

    # Separate intra-word letter gaps from larger inter-word spaces
    word_threshold = max(median_w * 0.85, float(np.percentile(positive_gaps, 68)))
    intra_gaps = [item for item in all_gaps if item[0] <= word_threshold]
    intra_vals = [max(0.0, g) for g, _, _ in intra_gaps]

    mean_gap = float(np.mean(intra_vals)) if intra_vals else 0.0
    std_gap = float(np.std(intra_vals)) if intra_vals else 0.0
    gap_cv = (std_gap / mean_gap) if mean_gap > 1.0 else (std_gap / max(1.0, median_w))
    crowded_ratio = crowded_count / max(1, len(all_gaps))

    flagged_boxes: list[dict[str, Any]] = []
    gap_markers: list[dict[str, Any]] = []
    for gap, g1, g2 in intra_gaps:
        if gap <= -max(2.0, median_w * 0.15) or (mean_gap > 1.5 and gap > mean_gap + 1.8 * std_gap):
            gx = min(g1["x"] + g1["w"], g2["x"])
            gw = max(4, abs(g2["x"] - (g1["x"] + g1["w"])))
            gy = min(g1["y"], g2["y"])
            gh = max(g1["y"] + g1["h"], g2["y"] + g2["h"]) - gy
            gap_markers.append({"x": gx, "y": gy, "w": gw, "h": gh})
            flagged_boxes.append(
                {
                    "x": gx,
                    "y": gy,
                    "w": gw,
                    "h": gh,
                    "reason": "Crowded/overlapping letters" if gap <= 0 else "Unusually wide gap inside word",
                }
            )

    penalty = max(0.0, (gap_cv - 0.45) * 60.0) + crowded_ratio * 95.0
    score = _clamp(95.0 - penalty)
    status = _status_from_score(score)

    if status == "typical":
        summary = "Spacing between individual letters appears steady and readable."
    elif status == "mild_variation":
        summary = "Some letters appear slightly crowded together or spaced unevenly within words."
    else:
        summary = "Noticeable irregularity in letter-to-letter spacing (crowding or uneven intra-word gaps) was detected."

    return {
        "id": "letter_spacing",
        "title": "Irregular Spacing Between Letters",
        "status": status,
        "status_label": _status_label(status),
        "score": round(score, 1),
        "summary": summary,
        "metrics": {
            "letter_gap_cv": round(gap_cv, 3),
            "crowded_pairs": crowded_count,
            "analyzed_gaps": len(all_gaps),
        },
        "flagged_boxes": flagged_boxes[:10],
        "gap_markers": gap_markers[:12],
    }


def _analyze_letter_size(lines: list[list[dict[str, Any]]]) -> dict[str, Any]:
    """Check consistency of glyph heights normalized per line."""
    norm_heights: list[float] = []
    flagged_boxes: list[dict[str, Any]] = []

    for line in lines:
        if len(line) < 2:
            continue
        med_h = float(np.median([g["h"] for g in line]))
        if med_h <= 1:
            continue
        for g in line:
            ratio = g["h"] / med_h
            norm_heights.append(ratio)
            # Natural ascenders/capitals reach ~1.4-1.6x x-height; flag stronger swings
            if ratio > 1.75 or ratio < 0.45:
                flagged_boxes.append(
                    {
                        "x": g["x"],
                        "y": g["y"],
                        "w": g["w"],
                        "h": g["h"],
                        "reason": f"Letter size differs markedly from line median ({ratio:.1f}x)",
                    }
                )

    if len(norm_heights) < 4:
        norm_heights = [1.0]

    height_cv = float(np.std(norm_heights) / max(0.1, np.mean(norm_heights)))
    q25, q75 = np.percentile(norm_heights, [25, 75])
    iqr_ratio = float(q75 - q25)
    outlier_pct = len(flagged_boxes) / max(1, len(norm_heights))

    penalty = max(0.0, (height_cv - 0.24) * 95.0) + max(0.0, (iqr_ratio - 0.28) * 75.0) + outlier_pct * 70.0
    score = _clamp(95.0 - penalty)
    status = _status_from_score(score)

    if status == "typical":
        summary = "Letter heights stay well-proportioned across lines (accounting for tall letters like b, d, t)."
    elif status == "mild_variation":
        summary = "Moderate variation in letter height was noticed across a few characters."
    else:
        summary = "Letter sizes fluctuate noticeably within the same line of writing."

    return {
        "id": "letter_size",
        "title": "Inconsistent Letter Sizes",
        "status": status,
        "status_label": _status_label(status),
        "score": round(score, 1),
        "summary": summary,
        "metrics": {
            "height_cv": round(height_cv, 3),
            "height_iqr_ratio": round(iqr_ratio, 3),
            "size_outlier_pct": round(outlier_pct * 100, 1),
        },
        "flagged_boxes": flagged_boxes[:10],
    }


def _analyze_baseline_alignment(lines: list[list[dict[str, Any]]], median_h: float) -> dict[str, Any]:
    """Fit linear baselines per text line to measure slant/tilt and vertical wander."""
    slopes_deg: list[float] = []
    jitters: list[float] = []
    line_fits: list[dict[str, Any]] = []
    flagged_boxes: list[dict[str, Any]] = []

    for line in lines:
        if len(line) < 3:
            continue
        xs = np.array([g["cx"] for g in line], dtype=np.float64)
        ys = np.array([g["bottom"] for g in line], dtype=np.float64)
        if np.ptp(xs) < 10:
            continue

        slope, intercept = np.polyfit(xs, ys, 1)
        angle_deg = float(np.degrees(np.arctan(slope)))
        preds = slope * xs + intercept
        residuals = np.abs(ys - preds)
        rms_norm = float(np.sqrt(np.mean(residuals ** 2)) / max(1.0, median_h))

        slopes_deg.append(abs(angle_deg))
        jitters.append(rms_norm)
        line_fits.append(
            {
                "x1": int(round(float(xs.min()))),
                "y1": int(round(float(slope * xs.min() + intercept))),
                "x2": int(round(float(xs.max()))),
                "y2": int(round(float(slope * xs.max() + intercept))),
                "angle_deg": round(angle_deg, 2),
            }
        )

        for g, res in zip(line, residuals):
            if res > median_h * 0.42:
                flagged_boxes.append(
                    {
                        "x": g["x"],
                        "y": g["y"],
                        "w": g["w"],
                        "h": g["h"],
                        "reason": "Character sits noticeably above or below the writing baseline",
                    }
                )

    mean_slope = float(np.mean(slopes_deg)) if slopes_deg else 0.0
    mean_jitter = float(np.mean(jitters)) if jitters else 0.15

    penalty = max(0.0, (mean_slope - 2.2) * 5.0) + max(0.0, (mean_jitter - 0.18) * 145.0)
    score = _clamp(96.0 - penalty)
    status = _status_from_score(score)

    if status == "typical":
        summary = "Writing stays fairly straight and follows a steady horizontal baseline."
    elif status == "mild_variation":
        summary = "Lines show slight upward/downward drift or mild letter-by-letter baseline bounce."
    else:
        summary = "Writing noticeably drifts off the baseline or bounces vertically along lines."

    return {
        "id": "baseline_alignment",
        "title": "Writing Alignment & Baseline Consistency",
        "status": status,
        "status_label": _status_label(status),
        "score": round(score, 1),
        "summary": summary,
        "metrics": {
            "avg_baseline_tilt_deg": round(mean_slope, 2),
            "baseline_jitter_ratio": round(mean_jitter, 3),
            "lines_measured": len(line_fits),
        },
        "flagged_boxes": flagged_boxes[:10],
        "line_fits": line_fits,
    }


def _analyze_incomplete_letters(
    ink: np.ndarray,
    glyphs: list[dict[str, Any]],
    micro_fragments: int,
    ocr_data: dict[str, Any],
) -> dict[str, Any]:
    """Detect fragmented strokes, sparsely filled glyphs, and low-confidence OCR spans."""
    low_fill_count = 0
    fragmented_count = 0
    flagged_boxes: list[dict[str, Any]] = []

    for g in glyphs:
        fill_ratio = g["area"] / max(1.0, float(g["w"] * g["h"]))
        if fill_ratio < 0.13:
            low_fill_count += 1
            flagged_boxes.append(
                {
                    "x": g["x"],
                    "y": g["y"],
                    "w": g["w"],
                    "h": g["h"],
                    "reason": "Faint, broken, or incomplete letter strokes",
                }
            )
        if g.get("parts", 1) >= 3:
            fragmented_count += 1

    frag_per_glyph = micro_fragments / max(1, len(glyphs))
    low_conf_lines = [l for l in ocr_data.get("lines", []) if l["confidence"] < 0.65]
    for l in low_conf_lines[:6]:
        flagged_boxes.append(
            {
                "x": l["x"],
                "y": l["y"],
                "w": l["w"],
                "h": l["h"],
                "reason": f"Low OCR legibility ({round(l['confidence'] * 100)}%) — possible incomplete or unclear letters",
            }
        )

    low_fill_pct = low_fill_count / max(1, len(glyphs))
    ocr_penalty = (len(low_conf_lines) / max(1, len(ocr_data.get("lines", [])))) * 28.0 if ocr_data.get("lines") else 12.0

    penalty = low_fill_pct * 90.0 + max(0.0, (frag_per_glyph - 0.35) * 28.0) + ocr_penalty
    score = _clamp(94.0 - penalty)
    status = _status_from_score(score)

    if status == "typical":
        summary = "Letters appear generally complete with connected strokes and clear form."
    elif status == "mild_variation":
        summary = "A few characters show broken strokes, faint sections, or lower recognition clarity."
    else:
        summary = "Multiple broken, incomplete, or hard-to-recognize letter segments were detected."

    return {
        "id": "incomplete_letters",
        "title": "Missing, Incomplete, or Poorly Formed Letters",
        "status": status,
        "status_label": _status_label(status),
        "score": round(score, 1),
        "summary": summary,
        "metrics": {
            "low_fill_glyphs": low_fill_count,
            "micro_fragment_ratio": round(frag_per_glyph, 2),
            "low_confidence_ocr_lines": len(low_conf_lines),
        },
        "flagged_boxes": flagged_boxes[:10],
    }


def _analyze_word_spacing_and_patterns(
    lines: list[list[dict[str, Any]]],
    median_w: float,
    median_h: float,
) -> dict[str, Any]:
    """Evaluate inter-word spacing ratios, crowding, and line-to-line layout patterns."""
    inter_word_gaps: list[float] = []
    all_positive_gaps: list[float] = []
    gap_pairs: list[tuple[float, dict[str, Any], dict[str, Any]]] = []

    for line in lines:
        for i in range(len(line) - 1):
            g1, g2 = line[i], line[i + 1]
            gap = float(g2["x"] - (g1["x"] + g1["w"]))
            if gap > 0:
                all_positive_gaps.append(gap)
                gap_pairs.append((gap, g1, g2))

    word_thresh = max(median_w * 0.9, float(np.percentile(all_positive_gaps, 70))) if len(all_positive_gaps) >= 4 else median_w * 1.1
    flagged_boxes: list[dict[str, Any]] = []
    excessive_gaps = 0

    for gap, g1, g2 in gap_pairs:
        if gap >= word_thresh:
            inter_word_gaps.append(gap)
            if gap > median_w * 3.6:
                excessive_gaps += 1
                gx = g1["x"] + g1["w"]
                flagged_boxes.append(
                    {
                        "x": gx,
                        "y": min(g1["y"], g2["y"]),
                        "w": max(4, int(gap)),
                        "h": max(g1["h"], g2["h"]),
                        "reason": "Unusually wide gap between words",
                    }
                )

    word_gap_cv = (
        float(np.std(inter_word_gaps) / max(1.0, np.mean(inter_word_gaps)))
        if len(inter_word_gaps) >= 2
        else 0.35
    )

    # Check line spacing consistency if multiple lines are present
    line_ys = [float(np.median([g["cy"] for g in line])) for line in lines]
    line_gaps = [line_ys[i + 1] - line_ys[i] for i in range(len(line_ys) - 1)]
    line_gap_cv = float(np.std(line_gaps) / max(1.0, np.mean(line_gaps))) if len(line_gaps) >= 2 else 0.15

    # Estimate whether words are running together (too few word breaks relative to line length)
    total_glyphs = sum(len(l) for l in lines)
    expected_min_breaks = max(1, total_glyphs // 10)
    crowded_words_penalty = 18.0 if (total_glyphs >= 14 and len(inter_word_gaps) < expected_min_breaks) else 0.0

    penalty = (
        max(0.0, (word_gap_cv - 0.38) * 60.0)
        + max(0.0, (line_gap_cv - 0.28) * 50.0)
        + min(excessive_gaps, 5) * 6.0
        + crowded_words_penalty
    )
    score = _clamp(94.0 - penalty)
    status = _status_from_score(score)

    if status == "typical":
        summary = "Word spacing and overall page organization follow a balanced, easy-to-follow rhythm."
    elif status == "mild_variation":
        summary = "Word spacing varies slightly across lines (a few tight or extra-wide spaces between words)."
    else:
        summary = "Word boundaries appear uneven—either words run closely together or spaces vary widely."

    return {
        "id": "word_spacing",
        "title": "Word Spacing & Overall Writing Patterns",
        "status": status,
        "status_label": _status_label(status),
        "score": round(score, 1),
        "summary": summary,
        "metrics": {
            "detected_word_breaks": len(inter_word_gaps),
            "word_gap_cv": round(word_gap_cv, 3),
            "line_count": len(lines),
            "avg_word_gap_to_char_ratio": round(
                (float(np.mean(inter_word_gaps)) / max(1.0, median_w)) if inter_word_gaps else 0.0, 2
            ),
        },
        "flagged_boxes": flagged_boxes[:8],
    }


def _render_annotated_image(
    rgb: np.ndarray,
    glyphs: list[dict[str, Any]],
    line_fits: list[dict[str, Any]],
    features: list[dict[str, Any]],
) -> str:
    """
    Create a visual overlay image showing baselines, detected characters,
    spacing anomalies, and flagged reversal/formation regions.
    """
    canvas = rgb.copy()

    # Draw fitted writing baselines (soft teal)
    for fit in line_fits:
        cv2.line(canvas, (fit["x1"], fit["y1"]), (fit["x2"], fit["y2"]), (46, 125, 130), 2, cv2.LINE_AA)

    # Draw subtle sage boxes for all detected glyphs
    for g in glyphs:
        cv2.rectangle(canvas, (g["x"], g["y"]), (g["x"] + g["w"], g["y"] + g["h"]), (90, 155, 115), 1)

    # Highlight flagged features with color-coded rectangles
    color_map = {
        "letter_reversals": (198, 40, 40),       # Rose/crimson
        "letter_formation": (171, 113, 119),     # Plum-rose
        "letter_spacing": (239, 108, 0),         # Amber
        "word_spacing": (239, 108, 0),           # Amber
        "letter_size": (142, 68, 173),           # Purple
        "baseline_alignment": (46, 125, 130),    # Teal
        "incomplete_letters": (211, 84, 0),      # Deep orange
    }

    for feat in features:
        color = color_map.get(feat["id"], (171, 113, 119))
        for box in feat.get("flagged_boxes", []):
            x, y, w, h = int(box["x"]), int(box["y"]), int(box["w"]), int(box["h"])
            cv2.rectangle(canvas, (x, y), (x + w, y + h), color, 2)

    blended = cv2.addWeighted(canvas, 0.85, rgb, 0.15, 0)
    bgr = cv2.cvtColor(blended, cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(".png", bgr)
    if not ok:
        return ""
    b64 = base64.b64encode(encoded.tobytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _compute_reliability(
    prep: dict[str, Any],
    glyph_count: int,
    line_count: int,
    ocr_data: dict[str, Any],
) -> dict[str, Any]:
    """Estimate analysis confidence/reliability based on sample size, image quality, and OCR confidence."""
    sharpness = prep["sharpness"]
    contrast = prep["contrast"]
    ocr_conf = ocr_data.get("avg_confidence", 0.0)

    sharpness_score = min(1.0, sharpness / 140.0)
    contrast_score = min(1.0, contrast / 95.0)
    sample_score = min(1.0, glyph_count / 28.0)
    ocr_factor = ocr_conf if ocr_data.get("lines") else 0.45

    reliability_pct = round(
        (0.25 * sharpness_score + 0.20 * contrast_score + 0.35 * sample_score + 0.20 * ocr_factor) * 100.0,
        1,
    )
    reliability_pct = _clamp(reliability_pct, 25.0, 96.0)

    if reliability_pct >= 75:
        level = "High"
    elif reliability_pct >= 52:
        level = "Moderate"
    else:
        level = "Low"

    reasons = [
        f"{glyph_count} letter shapes detected across {line_count} line(s)",
        f"Image contrast {'strong' if contrast >= 85 else 'moderate' if contrast >= 45 else 'low'}",
    ]
    if ocr_data.get("lines"):
        reasons.append(f"OCR recognition confidence {round(ocr_conf * 100)}%")
    else:
        reasons.append("OCR detected limited printed text; geometric OpenCV analysis was prioritized")

    return {
        "level": level,
        "score": reliability_pct,
        "reasons": reasons,
    }


def analyze_handwriting_image(
    file_bytes: bytes,
    filename: str | None = None,
    mimetype: str | None = None,
) -> dict[str, Any]:
    """
    Run the end-to-end handwriting analysis pipeline on uploaded JPG/JPEG/PNG bytes.
    """
    rgb, image_meta = validate_and_decode_image(file_bytes, filename=filename, mimetype=mimetype)
    prep = _preprocess_ink_mask(rgb)
    ocr_data = _run_ocr(rgb)
    seg = _extract_glyphs_and_lines(prep["ink"])

    glyphs = seg["glyphs"]
    lines = seg["lines"]
    median_h = seg["median_h"]
    median_w = seg["median_w"]

    f_formation = _analyze_letter_formation(prep["ink"], glyphs)
    f_reversals = _analyze_reversals(prep["ink"], glyphs, median_h, ocr_data)
    f_letter_space = _analyze_letter_spacing(lines, median_w)
    f_size = _analyze_letter_size(lines)
    f_baseline = _analyze_baseline_alignment(lines, median_h)
    f_incomplete = _analyze_incomplete_letters(prep["ink"], glyphs, seg["micro_fragments"], ocr_data)
    f_word_space = _analyze_word_spacing_and_patterns(lines, median_w, median_h)

    features = [
        f_formation,
        f_reversals,
        f_letter_space,
        f_size,
        f_baseline,
        f_incomplete,
        f_word_space,
    ]

    overall_score = round(float(np.mean([f["score"] for f in features])), 1)
    notable_count = sum(1 for f in features if f["status"] == "notable_variation")
    mild_count = sum(1 for f in features if f["status"] == "mild_variation")

    if notable_count >= 2 or overall_score < 58:
        screening_category = "Notable Writing Variations Observed"
        screening_level = "review"
        overall_summary = (
            "Multiple handwriting features—such as spacing, size consistency, baseline drift, or reversible letter shapes—"
            "showed notable variation. These observations do not diagnose dyslexia, but sharing this screening with a teacher "
            "or reading specialist can help guide supportive practice."
        )
    elif notable_count == 1 or mild_count >= 2 or overall_score < 78:
        screening_category = "Mild Writing Variations Observed"
        screening_level = "mild"
        overall_summary = (
            "The handwriting sample shows a mix of steady writing traits and a few mild variations. "
            "Targeted handwriting and spatial-spacing practice may be helpful; no single trait indicates dyslexia."
        )
    else:
        screening_category = "Typical Writing Patterns"
        screening_level = "typical"
        overall_summary = (
            "Overall letter formation, spacing, size consistency, and baseline alignment fall within a steady, "
            "readable range for this sample."
        )

    reliability = _compute_reliability(prep, len(glyphs), len(lines), ocr_data)
    annotated_image = _render_annotated_image(
        rgb,
        glyphs,
        f_baseline.get("line_fits", []),
        features,
    )

    visual_legend = [
        {"color": "#5a9b73", "label": "Detected Letters", "description": "Individual letter shapes isolated for spacing and size checks."},
        {"color": "#2e7d82", "label": "Baseline Alignment", "description": "Fitted writing line showing tilt and vertical bounce."},
        {"color": "#c62828", "label": "Reversal Candidates", "description": "Tall/looped letters (e.g., b/d, p/q style) flagged for visual review."},
        {"color": "#ef6c00", "label": "Spacing & Completeness", "description": "Crowded letters, uneven word gaps, or fragmented strokes."},
        {"color": "#8e44ad", "label": "Letter Size Outliers", "description": "Characters significantly taller or shorter than the line median."},
    ]

    observations = [
        f"{f['title']}: {f['summary']}"
        for f in features
        if f["status"] != "typical"
    ]
    if not observations:
        observations.append("All seven handwriting dimensions fell within the typical consistency range.")

    dl_out = run_dl_handwriting_inference(rgb=rgb, glyphs=glyphs, prep=prep)
    dl_screening = dl_out.get("dl_screening")
    letter_pattern_analysis = dl_out.get("letter_pattern_analysis")
    model_evaluation = dl_out.get("model_evaluation")

    dl_highlights: list[str] = []
    if dl_screening:
        dl_highlights.append(f"{dl_screening.get('label', 'DL Screening')}: {dl_screening.get('summary', '')}")

    pattern_highlights: list[str] = []
    if letter_pattern_analysis and letter_pattern_analysis.get("summary"):
        pattern_highlights.append(letter_pattern_analysis["summary"])

    combined_hw_summary = overall_summary
    if dl_out.get("status") == "ok" and dl_screening:
        combined_hw_summary = (
            f"Rule-based OpenCV/OCR consistency scored {overall_score}/100 ({screening_category}). "
            f"Deep Learning character screening ({dl_screening.get('characters_analyzed', 0)} cropped characters) "
            f"reported: {dl_screening.get('label')}. Combined screening observations help guide educational support "
            "and do not constitute a diagnosis."
        )
    elif dl_out.get("status") == "insufficient_data":
        combined_hw_summary = (
            f"Rule-based OpenCV/OCR consistency scored {overall_score}/100 ({screening_category}). "
            "Deep Learning character models reported insufficient isolated character crops for reliable character-level scoring."
        )

    combined_handwriting_report = {
        "headline": "Combined Handwriting Screening Report (CV + Deep Learning)",
        "summary": combined_hw_summary,
        "cv_highlights": observations,
        "dl_highlights": dl_highlights,
        "pattern_highlights": pattern_highlights,
        "limitations": (
            "Rule-based CV measures spatial layout (baselines, word/letter gaps, size consistency) across the full page, "
            "while the Deep Learning models classify isolated cropped characters trained on public datasets without child-level IDs. "
            "Neither method diagnoses dyslexia."
        ),
        "disclaimer": DISCLAIMER_TEXT,
    }

    return {
        "success": True,
        "image_meta": image_meta,
        "annotated_image": annotated_image,
        "visual_legend": visual_legend,
        "ocr": {
            "recognized_text": ocr_data["recognized_text"],
            "word_count": ocr_data["word_count"],
            "avg_confidence": round(ocr_data["avg_confidence"] * 100, 1),
        },
        "overall": {
            "consistency_score": overall_score,
            "screening_category": screening_category,
            "screening_level": screening_level,
            "summary": overall_summary,
        },
        "reliability": reliability,
        "features": features,
        "observations": observations,
        "cv_analysis": {
            "source": "Rule-Based OpenCV & RapidOCR",
            "overall": {
                "consistency_score": overall_score,
                "screening_category": screening_category,
                "screening_level": screening_level,
                "summary": overall_summary,
            },
            "features": features,
            "observations": observations,
        },
        "dl_status": dl_out.get("status"),
        "dl_message": dl_out.get("message"),
        "dl_screening": dl_screening,
        "letter_pattern_analysis": letter_pattern_analysis,
        "model_evaluation": model_evaluation,
        "combined_handwriting_report": combined_handwriting_report,
        "disclaimer": DISCLAIMER_TEXT,
    }


def combine_assessments(
    game_result: dict[str, Any] | None,
    handwriting_result: dict[str, Any] | None,
) -> dict[str, Any]:
    """
    Combine Game Assessment and Handwriting Analysis into unified screening observations
    and an encouraging, student-friendly report.
    """
    has_game = bool(game_result and game_result.get("prediction"))
    has_hw = bool(handwriting_result and handwriting_result.get("overall"))

    if not has_game and not has_hw:
        raise ImageValidationError("Complete at least one assessment (Game or Handwriting) to generate a combined report.")

    game_high_risk = has_game and game_result.get("prediction") == "Dyslexic"
    hw_level = handwriting_result["overall"]["screening_level"] if has_hw else None

    combined_observations: list[str] = []
    strengths: list[str] = []
    focus_areas: list[str] = []
    practice_tips: list[str] = []

    if has_game:
        metrics = game_result.get("metrics") or {}
        acc_pct = round(float(metrics.get("Avg_Accuracy", 0)) * 100, 1) if "Avg_Accuracy" in metrics else None
        if game_high_risk:
            combined_observations.append(
                "Game Assessment indicated elevated challenges with rapid letter discrimination and target-letter focus."
            )
            focus_areas.append("Visual letter recognition speed (distinguishing lookalike letters like b, d, p, q)")
            practice_tips.append("Play short, fun matching games focusing on one confusing letter pair at a time (e.g., b vs. d).")
        else:
            combined_observations.append(
                f"Game Assessment showed steady visual attention and letter-target accuracy"
                + (f" ({acc_pct}%)." if acc_pct is not None else ".")
            )
            strengths.append("Strong visual focus and quick recognition during the bubble-popping game")

    if has_hw:
        hw_score = handwriting_result["overall"]["consistency_score"]
        features = handwriting_result.get("features", [])
        typical_feats = [f["title"] for f in features if f["status"] == "typical"]
        flagged_feats = [f for f in features if f["status"] != "typical"]

        if hw_level == "review":
            combined_observations.append(
                f"Handwriting Analysis (consistency {hw_score}/100) highlighted notable variations across "
                f"{len(flagged_feats)} writing pattern(s) that benefit from guided practice."
            )
        elif hw_level == "mild":
            combined_observations.append(
                f"Handwriting Analysis (consistency {hw_score}/100) found mostly readable writing with mild variations in "
                f"{len(flagged_feats)} area(s)."
            )
        else:
            combined_observations.append(
                f"Handwriting Analysis (consistency {hw_score}/100) showed steady letter formation, spacing, and alignment."
            )

        dl_scr = handwriting_result.get("dl_screening")
        if dl_scr and dl_scr.get("status") not in (None, "insufficient_data"):
            combined_observations.append(
                f"Deep Learning Character Screening ({dl_scr.get('characters_analyzed', 0)} cropped letters): "
                f"{dl_scr.get('label')}."
            )

        pat_scr = handwriting_result.get("letter_pattern_analysis")
        if pat_scr and pat_scr.get("distribution_pct"):
            dist = pat_scr["distribution_pct"]
            combined_observations.append(
                f"Letter-Pattern Classifier (Gambo): Normal {dist.get('Normal', 0)}%, "
                f"Reversal {dist.get('Reversal', 0)}%, Corrected {dist.get('Corrected', 0)}%."
            )

        for title in typical_feats[:3]:
            strengths.append(f"Consistent {title.lower()}")
        for feat in flagged_feats[:4]:
            focus_areas.append(f"{feat['title']}: {feat['summary']}")

        # Tailored child-friendly tips based on specific handwriting observations
        flagged_ids = {f["id"] for f in flagged_feats}
        if "letter_reversals" in flagged_ids:
            practice_tips.append("Use multi-sensory cues like 'bed' hand trick or tracing letters in sand/air to anchor b and d.")
        if "letter_spacing" in flagged_ids or "word_spacing" in flagged_ids:
            practice_tips.append("Try placing a popsicle stick or finger space between words to keep spacing even.")
        if "baseline_alignment" in flagged_ids or "letter_size" in flagged_ids:
            practice_tips.append("Practice on wide-ruled or highlighted-baseline paper so tall and small letters sit comfortably.")
        if "letter_formation" in flagged_ids or "incomplete_letters" in flagged_ids:
            practice_tips.append("Warm up with slow, large sky-writing strokes before writing smaller words on paper.")

    if has_game and has_hw:
        if game_high_risk and hw_level in {"review", "mild"}:
            overall_status = "Recommended for Specialist Consultation"
            overall_badge = "review"
            synthesis = (
                "Both the cognitive letter game and the handwriting screening showed patterns worth closer attention. "
                "Combining both perspectives helps educators tailor early reading and writing support—while a formal "
                "evaluation by an educational specialist is needed for any diagnosis."
            )
        elif game_high_risk or hw_level == "review":
            overall_status = "Mixed Indicators — Supportive Follow-Up Advised"
            overall_badge = "mild"
            synthesis = (
                "One assessment highlighted patterns to practice while the other showed stronger performance. "
                "Monitoring progress over time and sharing both results with a teacher is recommended."
            )
        elif hw_level == "mild":
            overall_status = "Mostly Typical with Mild Handwriting Variations"
            overall_badge = "mild"
            synthesis = (
                "Game performance fell within the typical range and handwriting showed only mild variations common in growing writers."
            )
        else:
            overall_status = "Typical Screening Profile Across Both Methods"
            overall_badge = "typical"
            synthesis = (
                "Both the interactive letter game and handwriting analysis showed consistent, typical patterns."
            )
    elif has_game:
        overall_status = "Partial Screening (Game Only)"
        overall_badge = "review" if game_high_risk else "typical"
        synthesis = "Complete the Handwriting Analysis module to combine visual-motor writing observations with your game results."
    else:
        overall_status = "Partial Screening (Handwriting Only)"
        overall_badge = hw_level or "mild"
        synthesis = "Complete the Game Assessment module to combine cognitive response speed with your handwriting observations."

    if not strengths:
        strengths.append("Completed the screening step carefully—every practice session helps build confidence!")
    if not practice_tips:
        practice_tips.append("Keep reading aloud together and doing short, enjoyable 5-minute writing activities.")

    return {
        "success": True,
        "completed_modules": {
            "game": has_game,
            "handwriting": has_hw,
        },
        "overall": {
            "status": overall_status,
            "badge": overall_badge,
            "synthesis": synthesis,
        },
        "combined_observations": combined_observations,
        "student_report": {
            "headline": "Your Learning & Writing Snapshot",
            "encouragement": (
                "Everyone learns to read and write at their own pace! This snapshot looks at how you spot letters "
                "in games and how your letters look on paper so we can celebrate what you do well and pick helpful ways to practice."
            ),
            "strengths": strengths,
            "focus_areas": focus_areas,
            "practice_tips": practice_tips,
            "next_steps": (
                "Share this educational summary with a parent, teacher, or learning specialist. "
                "If challenges persist, a qualified specialist can provide a complete professional evaluation."
            ),
        },
        "disclaimer": DISCLAIMER_TEXT,
    }
