"""
Phase 2: OpenCV Preprocessing & Leak-Free Dataset Preparation.

Provides:
- Shared OpenCV preprocessing functions used identically in training and inference.
- Deduplication, conflicting-label removal, near-duplicate grouping, and stratified
  Train / Validation / Test splits for:
  1. Multilingual AI-Based Dyslexia Detection (binary: Non-Dyslexia=0, Dyslexia=1)
  2. Gambo Letter-Pattern Dataset (3-class: Normal=0, Reversal=1, Corrected=2)
- Explicit documentation when participant IDs are unavailable in source metadata.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASETS_DIR = REPO_ROOT / "datasets"
PREPARED_DIR = DATASETS_DIR / "prepared"

DYSLEXIA_IMG_SIZE = 128
GAMBO_IMG_SIZE = 64
GAMBO_CLASSES = ["Normal", "Reversal", "Corrected"]


def _resize_pad(gray: np.ndarray, target_size: int, pad_value: int) -> np.ndarray:
    """Resize preserving aspect ratio and center-pad to a square image."""
    h, w = gray.shape[:2]
    if h == 0 or w == 0:
        return np.full((target_size, target_size), pad_value, dtype=np.uint8)
    scale = (target_size - 8) / float(max(h, w))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(gray, (new_w, new_h), interpolation=interp)

    canvas = np.full((target_size, target_size), pad_value, dtype=np.uint8)
    y_off = (target_size - new_h) // 2
    x_off = (target_size - new_w) // 2
    canvas[y_off : y_off + new_h, x_off : x_off + new_w] = resized
    return canvas


def preprocess_dyslexia_character(image: np.ndarray, target_size: int = DYSLEXIA_IMG_SIZE) -> np.ndarray:
    """
    OpenCV preprocessing for character-level paper-photo handwriting images:
    grayscale -> noise removal -> illumination background normalization ->
    CLAHE contrast enhancement -> aspect-preserving resize & pad -> [0, 1] RGB stack.
    """
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    # Noise removal preserving edges/dots
    denoised = cv2.GaussianBlur(gray, (3, 3), 0)

    # Smooth background normalization (removes uneven camera shadows while keeping strokes)
    k = max(25, (min(denoised.shape[:2]) // 4) | 1)
    bg = cv2.GaussianBlur(denoised, (k, k), 0)
    bg = np.maximum(bg, 1)
    norm_bg = np.clip((denoised.astype(np.float32) / bg.astype(np.float32)) * 225.0, 0, 255).astype(np.uint8)

    # Contrast enhancement
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(norm_bg)

    pad_val = int(np.percentile(enhanced, 85))
    squared = _resize_pad(enhanced, target_size, pad_value=pad_val)
    arr = squared.astype(np.float32) / 255.0
    return np.stack([arr, arr, arr], axis=-1)


def preprocess_gambo_character(
    image: np.ndarray,
    target_size: int = GAMBO_IMG_SIZE,
    invert_dark_ink: bool = False,
) -> np.ndarray:
    """
    OpenCV preprocessing for isolated letter-pattern images (white strokes on black canvas):
    grayscale -> optional background inversion for paper photos -> noise removal ->
    contrast stretch -> aspect-preserving resize & pad -> [0, 1] RGB stack.
    """
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    if invert_dark_ink:
        # Convert dark ink on light paper into clean white strokes on black canvas
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        inv = 255 - blurred
        p_low = float(np.percentile(inv, 45))
        scaled = np.clip((inv.astype(np.float32) - p_low) * (255.0 / max(15.0, 255.0 - p_low)), 0, 255).astype(np.uint8)
        gray = cv2.bitwise_and(scaled, cv2.dilate(thresh, np.ones((3, 3), np.uint8)))
    else:
        gray = cv2.GaussianBlur(gray, (3, 3), 0)

    p2, p98 = np.percentile(gray, [2, 98])
    if p98 > p2 + 5:
        stretched = np.clip((gray.astype(np.float32) - p2) * (255.0 / (p98 - p2)), 0, 255).astype(np.uint8)
    else:
        stretched = gray

    squared = _resize_pad(stretched, target_size, pad_value=0)
    arr = squared.astype(np.float32) / 255.0
    return np.stack([arr, arr, arr], axis=-1)


def _perceptual_group_key(gray_img: np.ndarray) -> str:
    """Coarse 8x8 quantized thumbnail hash to cluster near-identical character crops."""
    small = cv2.resize(gray_img, (8, 8), interpolation=cv2.INTER_AREA)
    mean_v = float(np.mean(small))
    bits = "".join("1" if float(v) > mean_v else "0" for v in small.flatten())
    return bits


def prepare_multilingual_dyslexia(seed: int = 42) -> dict[str, Any]:
    """
    Prepare Multilingual Dyslexia dataset:
    - Exclude exact duplicate SHA256 copies and any cross-class conflicting SHA256 hashes.
    - Group near-duplicate thumbnails before stratified Train (70%) / Val (15%) / Test (15%) split.
    - Log participant-ID unavailability transparently.
    """
    base_dir = DATASETS_DIR / "multilingual_dyslexia"
    csv_path = base_dir / "raw" / "Bilingual_Handwriting_Dataset_Metadata.csv"
    extract_root = base_dir / "extracted"

    df = pd.read_csv(csv_path)
    participant_ids_available = not df["participant_id"].eq("TO_BE_COMPLETED_FROM_SOURCE_MAPPING").all()

    sha_to_rows: dict[str, list[pd.Series]] = defaultdict(list)
    for _, row in df.iterrows():
        sha_to_rows[str(row["sha256"])].append(row)

    clean_records: list[dict[str, Any]] = []
    excluded_conflicts = 0
    excluded_exact_dups = 0

    for sha, rows in sorted(sha_to_rows.items()):
        labels = {str(r["class_label"]) for r in rows}
        if len(labels) > 1:
            excluded_conflicts += len(rows)
            continue
        excluded_exact_dups += len(rows) - 1
        rep = rows[0]
        img_path = extract_root / str(rep["relative_path"])
        if not img_path.exists():
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        y_label = 1 if "YES" in str(rep["class_label"]).upper() else 0
        clean_records.append(
            {
                "path": str(img_path),
                "sha256": sha,
                "label": y_label,
                "class_name": "Dyslexia" if y_label == 1 else "Non-Dyslexia",
                "group_key": _perceptual_group_key(gray),
            }
        )

    rec_df = pd.DataFrame(clean_records)
    # StratifiedGroupKFold (~70% train, ~15% val, ~15% test using 7 folds -> 5 train, 1 val, 1 test)
    sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=seed)
    folds = list(sgkf.split(rec_df, rec_df["label"], rec_df["group_key"]))
    # Assign fold ids
    fold_id = np.zeros(len(rec_df), dtype=int)
    for f_idx, (_, test_idx) in enumerate(folds):
        fold_id[test_idx] = f_idx

    rec_df["split"] = np.where(fold_id == 0, "test", np.where(fold_id == 1, "val", "train"))

    out_dir = PREPARED_DIR / "multilingual_dyslexia"
    out_dir.mkdir(parents=True, exist_ok=True)
    rec_df.to_csv(out_dir / "splits.csv", index=False)

    split_summary = {
        split: {
            "total": int((rec_df["split"] == split).sum()),
            "dyslexia_yes": int(((rec_df["split"] == split) & (rec_df["label"] == 1)).sum()),
            "non_dyslexia_no": int(((rec_df["split"] == split) & (rec_df["label"] == 0)).sum()),
        }
        for split in ("train", "val", "test")
    }

    return {
        "raw_rows": int(len(df)),
        "unique_clean_images": int(len(rec_df)),
        "excluded_exact_duplicates": int(excluded_exact_dups),
        "excluded_cross_class_conflicts": int(excluded_conflicts),
        "participant_ids_available": bool(participant_ids_available),
        "splitting_strategy": (
            "StratifiedGroupKFold on perceptual image-similarity groups after exact SHA256 deduplication "
            "(participant_id is marked TO_BE_COMPLETED_FROM_SOURCE_MAPPING in source metadata, so true "
            "child-level grouping is not encoded in the deposited archive)."
        ),
        "splits": split_summary,
        "splits_csv": str(out_dir / "splits.csv"),
    }


def prepare_gambo_letter_patterns(
    max_per_class_train: int = 3500,
    max_per_class_test: int = 1200,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Prepare Gambo Letter-Pattern dataset (Normal, Reversal, Corrected):
    - Deduplicate within Train and Test via MD5.
    - Guarantee zero MD5 overlap between Train/Val and Test.
    - Create stratified Train (85%) and Val (15%) from Train folder, keeping Test strictly held out.
    """
    rng = random.Random(seed)
    gambo_root = DATASETS_DIR / "gambo_handwriting" / "extracted" / "Gambo"

    train_records: list[dict[str, Any]] = []
    train_hashes: set[str] = set()

    for cls_idx, cls_name in enumerate(GAMBO_CLASSES):
        cls_dir = gambo_root / "Train" / cls_name
        files = sorted(cls_dir.glob("*.png"))
        rng.shuffle(files)

        kept_cls: list[dict[str, Any]] = []
        seen_local: set[str] = set()
        for p in files:
            h = hashlib.md5(p.read_bytes()).hexdigest()
            if h in seen_local or h in train_hashes:
                continue
            seen_local.add(h)
            train_hashes.add(h)
            kept_cls.append({"path": str(p), "md5": h, "label": cls_idx, "class_name": cls_name})
            if len(kept_cls) >= max_per_class_train:
                break
        train_records.extend(kept_cls)

    train_df = pd.DataFrame(train_records)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
    tr_idx, val_idx = next(sss.split(train_df, train_df["label"]))
    train_df["split"] = "train"
    train_df.loc[val_idx, "split"] = "val"

    test_records: list[dict[str, Any]] = []
    test_hashes: set[str] = set()
    skipped_train_overlap = 0

    for cls_idx, cls_name in enumerate(GAMBO_CLASSES):
        cls_dir = gambo_root / "Test" / cls_name
        files = sorted(cls_dir.glob("*.png"))
        rng.shuffle(files)

        kept_cls: list[dict[str, Any]] = []
        for p in files:
            h = hashlib.md5(p.read_bytes()).hexdigest()
            if h in train_hashes:
                skipped_train_overlap += 1
                continue
            if h in test_hashes:
                continue
            test_hashes.add(h)
            kept_cls.append({"path": str(p), "md5": h, "label": cls_idx, "class_name": cls_name, "split": "test"})
            if len(kept_cls) >= max_per_class_test:
                break
        test_records.extend(kept_cls)

    full_df = pd.concat([train_df, pd.DataFrame(test_records)], ignore_index=True)
    out_dir = PREPARED_DIR / "gambo_handwriting"
    out_dir.mkdir(parents=True, exist_ok=True)
    full_df.to_csv(out_dir / "splits.csv", index=False)

    split_summary = {
        split: {cls_name: int(((full_df["split"] == split) & (full_df["class_name"] == cls_name)).sum()) for cls_name in GAMBO_CLASSES}
        for split in ("train", "val", "test")
    }

    return {
        "participant_ids_available": False,
        "skipped_test_train_overlap": int(skipped_train_overlap),
        "splitting_strategy": (
            "MD5-deduplicated stratified split from official Train/Test directories with strict removal of any "
            "Test sample matching a Train MD5 hash (no participant IDs are provided in the Gambo dataset)."
        ),
        "splits": split_summary,
        "splits_csv": str(out_dir / "splits.csv"),
    }


def run_phase2() -> dict[str, Any]:
    PREPARED_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {
        "multilingual_dyslexia": prepare_multilingual_dyslexia(),
        "gambo_handwriting": prepare_gambo_letter_patterns(),
        "potential_dysgraphia": {
            "status": "Audited separately and excluded from Dyslexia / Gambo classifiers to preserve label integrity."
        },
    }
    manifest_path = PREPARED_DIR / "prepared_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return manifest


if __name__ == "__main__":
    run_phase2()
