"""
Phase 1: Download and Audit Public Children's Handwriting Datasets.

Downloads datasets via their official endpoints into `<repo_root>/datasets/`:
1. Multilingual AI-Based Dyslexia Detection (Mendeley: b37s8b94nv v1)
2. Gambo Dyslexia Handwriting Dataset (Kaggle: drizasazanitaisa/dyslexia-handwriting-dataset)
3. Potential Dysgraphia Handwriting Dataset (Mendeley: 39hr8dx76p v1)

Performs integrity, duplicate, missing-label, class-balance, and licensing audits.
Keeps dyslexia, letter-pattern (Normal/Reversal/Corrected), and dysgraphia labels
strictly separate.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from PIL import Image, UnidentifiedImageError

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASETS_DIR = REPO_ROOT / "datasets"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

MENDELEY_DATASETS = {
    "multilingual_dyslexia": {
        "dataset_id": "b37s8b94nv",
        "version": 1,
        "url": "https://data.mendeley.com/datasets/b37s8b94nv/1",
        "api_url": "https://data.mendeley.com/public-api/datasets/b37s8b94nv",
        "label_type": "Confirmed / Study Dyslexia vs Non-Dyslexia (separate dataset)",
    },
    "potential_dysgraphia": {
        "dataset_id": "39hr8dx76p",
        "version": 1,
        "url": "https://data.mendeley.com/datasets/39hr8dx76p/1",
        "api_url": "https://data.mendeley.com/public-api/datasets/39hr8dx76p",
        "label_type": "Potential Dysgraphia vs Low-Potential Dysgraphia (DO NOT mix with Dyslexia)",
    },
}

KAGGLE_GAMBO = {
    "key": "gambo_handwriting",
    "slug": "drizasazanitaisa/dyslexia-handwriting-dataset",
    "url": "https://www.kaggle.com/datasets/drizasazanitaisa/dyslexia-handwriting-dataset",
    "download_url": "https://www.kaggle.com/api/v1/datasets/download/drizasazanitaisa/dyslexia-handwriting-dataset",
    "label_type": "Letter-Pattern Categories (Normal / Reversal / Corrected — separate from clinical dyslexia diagnosis)",
}


def _stream_download(url: str, dest: Path, expected_sha256: str | None = None) -> Path:
    """Download a file via HTTP streaming if not already valid on disk."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        if expected_sha256:
            h = hashlib.sha256(dest.read_bytes()).hexdigest()
            if h.lower() == expected_sha256.lower():
                return dest
        else:
            return dest

    with requests.get(url, stream=True, timeout=120, allow_redirects=True) as resp:
        resp.raise_for_status()
        tmp = dest.with_suffix(dest.suffix + ".part")
        with open(tmp, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 256):
                if chunk:
                    f.write(chunk)
        shutil.move(str(tmp), str(dest))
    return dest


def _find_7z() -> str | None:
    for candidate in [
        shutil.which("7z"),
        r"C:\Program Files\7-Zip\7z.exe",
        r"C:\Program Files (x86)\7-Zip\7z.exe",
    ]:
        if candidate and Path(candidate).exists():
            return str(candidate)
    return None


def _extract_archive_safe(archive_path: Path, extract_dir: Path) -> None:
    """Extract zip or rar archive cleanly, including nested archives."""
    extract_dir.mkdir(parents=True, exist_ok=True)
    suffix = archive_path.suffix.lower()

    if suffix == ".zip":
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extractall(extract_dir)
    elif suffix == ".rar":
        seven_z = _find_7z()
        if not seven_z:
            raise RuntimeError(f"7-Zip is required to extract {archive_path.name} but was not found.")
        pwd_match = re.search(r"password\s+([A-Za-z0-9_!@#$%^&*-]+)", archive_path.stem, re.IGNORECASE)
        cmd = [seven_z, "x", "-y", f"-o{extract_dir}"]
        if pwd_match:
            cmd.append(f"-p{pwd_match.group(1)}")
        cmd.append(str(archive_path))
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"Failed to extract {archive_path.name}: {res.stderr or res.stdout}")


def _extract_all_archives(root_archive: Path, extract_dir: Path) -> None:
    marker = extract_dir / ".extracted_v2_ok"
    if marker.exists():
        return
    _extract_archive_safe(root_archive, extract_dir)

    # Extract any nested .zip or .rar archives found inside extract_dir
    for nested in sorted(extract_dir.rglob("*")):
        if nested.is_file() and nested.suffix.lower() in {".zip", ".rar"}:
            print(f"Extracting nested archive {nested.name}...")
            _extract_archive_safe(nested, nested.parent)

    marker.write_text("ok", encoding="utf-8")


def download_mendeley_dataset(key: str, cfg: dict[str, Any]) -> dict[str, Any]:
    """Download all files and metadata for a Mendeley dataset via official public API."""
    target_dir = DATASETS_DIR / key
    raw_dir = target_dir / "raw"
    extract_dir = target_dir / "extracted"
    raw_dir.mkdir(parents=True, exist_ok=True)

    resp = requests.get(cfg["api_url"], timeout=30)
    resp.raise_for_status()
    meta = resp.json()

    (target_dir / "mendeley_metadata.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )

    files_list = meta.get("files") or []
    if not files_list:
        f_resp = requests.get(f"{cfg['api_url']}/files", params={"folder_id": "root"}, timeout=30)
        if f_resp.ok:
            files_list = f_resp.json()

    downloaded_files: list[str] = []
    for fobj in files_list:
        fname = fobj["filename"]
        cd = fobj.get("content_details") or {}
        durl = cd.get("download_url")
        sha = cd.get("sha256_hash")
        if not durl:
            continue
        out_path = raw_dir / fname
        print(f"Downloading {key}/{fname} ({fobj.get('size', 0) / (1024*1024):.2f} MB)...")
        _stream_download(durl, out_path, expected_sha256=sha)
        downloaded_files.append(fname)

        if out_path.suffix.lower() in {".zip", ".rar"}:
            print(f"Extracting {fname} -> {extract_dir}...")
            _extract_all_archives(out_path, extract_dir)

    licence = meta.get("data_licence") or {}
    return {
        "name": meta.get("name"),
        "doi": meta.get("doi"),
        "url": cfg["url"],
        "license": licence.get("full_name") or licence.get("short_name") or "See Mendeley metadata",
        "license_url": licence.get("url"),
        "label_type": cfg["label_type"],
        "downloaded_files": downloaded_files,
        "raw_dir": str(raw_dir),
        "extract_dir": str(extract_dir),
    }


def download_gambo_kaggle() -> dict[str, Any]:
    """Download Gambo Dyslexia Handwriting Dataset via Kaggle official API v1 bundle URL."""
    target_dir = DATASETS_DIR / KAGGLE_GAMBO["key"]
    raw_dir = target_dir / "raw"
    extract_dir = target_dir / "extracted"
    zip_path = raw_dir / "dyslexia-handwriting-dataset.zip"

    print("Downloading Gambo Dyslexia Handwriting Dataset from Kaggle...")
    _stream_download(KAGGLE_GAMBO["download_url"], zip_path)
    print(f"Extracting {zip_path.name} -> {extract_dir}...")
    _extract_all_archives(zip_path, extract_dir)

    return {
        "name": "Dyslexia Handwriting Dataset (Gambo)",
        "url": KAGGLE_GAMBO["url"],
        "license": "Public Kaggle dataset (check Kaggle dataset page terms; academic/research screening use)",
        "license_url": KAGGLE_GAMBO["url"],
        "label_type": KAGGLE_GAMBO["label_type"],
        "downloaded_files": [zip_path.name],
        "raw_dir": str(raw_dir),
        "extract_dir": str(extract_dir),
    }


def audit_directory(root_dir: Path) -> dict[str, Any]:
    """Inspect folder structure, images, corrupted files, duplicates, and CSV files."""
    if not root_dir.exists():
        return {"exists": False}

    folder_counts: Counter[str] = Counter()
    ext_counts: Counter[str] = Counter()
    corrupted: list[str] = []
    md5_map: dict[str, list[str]] = defaultdict(list)
    dimensions: list[tuple[int, int]] = []
    csv_summaries: list[dict[str, Any]] = []

    for path in sorted(root_dir.rglob("*")):
        if not path.is_file() or path.name == ".extracted_ok":
            continue
        rel = str(path.relative_to(root_dir))
        suffix = path.suffix.lower()

        if suffix in IMAGE_EXTS:
            ext_counts[suffix] += 1
            parent_rel = str(path.parent.relative_to(root_dir))
            folder_counts[parent_rel] += 1

            raw_bytes = path.read_bytes()
            md5 = hashlib.md5(raw_bytes).hexdigest()
            md5_map[md5].append(rel)

            try:
                with Image.open(path) as img:
                    img.verify()
                with Image.open(path) as img:
                    dimensions.append(img.size)
            except (UnidentifiedImageError, OSError, ValueError):
                corrupted.append(rel)
        elif suffix == ".csv":
            try:
                df = pd.read_csv(path)
                csv_summaries.append(
                    {
                        "file": rel,
                        "rows": int(len(df)),
                        "columns": list(df.columns),
                        "missing_counts": {k: int(v) for k, v in df.isnull().sum().to_dict().items() if v > 0},
                    }
                )
            except Exception as exc:
                csv_summaries.append({"file": rel, "error": str(exc)})

    duplicate_groups = [paths for paths in md5_map.values() if len(paths) > 1]
    duplicate_extra_count = sum(len(g) - 1 for g in duplicate_groups)

    dim_summary = {}
    if dimensions:
        ws = [d[0] for d in dimensions]
        hs = [d[1] for d in dimensions]
        dim_summary = {
            "min_width": min(ws),
            "max_width": max(ws),
            "min_height": min(hs),
            "max_height": max(hs),
        }

    return {
        "exists": True,
        "total_images": sum(ext_counts.values()),
        "extensions": dict(ext_counts),
        "folder_image_counts": dict(folder_counts),
        "corrupted_images": corrupted,
        "corrupted_count": len(corrupted),
        "duplicate_groups_count": len(duplicate_groups),
        "duplicate_extra_images": duplicate_extra_count,
        "sample_duplicate_groups": duplicate_groups[:5],
        "dimensions": dim_summary,
        "csv_files": csv_summaries,
    }


def run_phase1() -> dict[str, Any]:
    """Download all three datasets and write a comprehensive audit report."""
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"datasets": {}}

    # 1. Multilingual Dyslexia Dataset (Mendeley)
    m1_info = download_mendeley_dataset("multilingual_dyslexia", MENDELEY_DATASETS["multilingual_dyslexia"])
    m1_audit = audit_directory(DATASETS_DIR / "multilingual_dyslexia")
    report["datasets"]["multilingual_dyslexia"] = {"source": m1_info, "audit": m1_audit}

    # 2. Gambo Dyslexia Handwriting Dataset (Kaggle)
    gambo_info = download_gambo_kaggle()
    gambo_audit = audit_directory(DATASETS_DIR / "gambo_handwriting")
    report["datasets"]["gambo_handwriting"] = {"source": gambo_info, "audit": gambo_audit}

    # 3. Potential Dysgraphia Dataset (Mendeley)
    m3_info = download_mendeley_dataset("potential_dysgraphia", MENDELEY_DATASETS["potential_dysgraphia"])
    m3_audit = audit_directory(DATASETS_DIR / "potential_dysgraphia")
    report["datasets"]["potential_dysgraphia"] = {"source": m3_info, "audit": m3_audit}

    audit_json_path = DATASETS_DIR / "dataset_audit_report.json"
    audit_json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Build readable markdown summary
    lines = ["# Handwriting Datasets Audit Summary", ""]
    for key, entry in report["datasets"].items():
        src = entry["source"]
        aud = entry["audit"]
        lines.extend(
            [
                f"## {src.get('name', key)} (`{key}`)",
                f"- **Source URL**: {src.get('url')}",
                f"- **License**: {src.get('license')}",
                f"- **Label Scope**: {src.get('label_type')}",
                f"- **Total Images**: {aud.get('total_images', 0)}",
                f"- **Corrupted Images**: {aud.get('corrupted_count', 0)}",
                f"- **Exact Duplicate Images (extra copies)**: {aud.get('duplicate_extra_images', 0)} (across {aud.get('duplicate_groups_count', 0)} groups)",
                f"- **Dimensions**: {aud.get('dimensions')}",
                f"- **Folder Breakdown**:",
            ]
        )
        for folder, cnt in sorted(aud.get("folder_image_counts", {}).items()):
            lines.append(f"  - `{folder}`: {cnt}")
        if aud.get("csv_files"):
            lines.append("- **CSV Files**:")
            for csv_info in aud["csv_files"]:
                lines.append(f"  - `{csv_info.get('file')}` ({csv_info.get('rows')} rows): columns={csv_info.get('columns')}, missing={csv_info.get('missing_counts')}")
        lines.append("")

    summary_md_path = DATASETS_DIR / "dataset_summary.md"
    summary_md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nPhase 1 audit complete. Reports saved to:\n- {audit_json_path}\n- {summary_md_path}")
    return report


if __name__ == "__main__":
    run_phase1()
