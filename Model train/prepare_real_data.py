#!/usr/bin/env python3
"""
==============================================================================
     Bangla Voice Dataset Preparation Pipeline (Zero-Duplication Mapping)
      (Reads ../Copy of Data Collect (group D).xlsx + 11 Speaker Folders)
==============================================================================
Maps all existing speaker voice recordings directly without copying or duplicating
audio files (~23,099+ recordings across Positive, Negative, Neutral classes):
  1. Reads Excel prompts from ../Copy of Data Collect (group D).xlsx
  2. Resolves each speaker's Positive / Negative / Neutral folder & serial IDs
  3. Links each recording using portable relative paths from Model train/
     (e.g. ../Abdullah All Rafi/Positive/Pos_si_0001.mp3)
  4. Saves Model train/data/bangla_multimodal_dataset.csv
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import openpyxl
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_ROOT = PROJECT_ROOT.parent

CATEGORIES = {
    "Positive": ("Pos_si_", ["positive", "positivee", "positive dataset", "positive data"], ["Positive ", "Positive"]),
    "Negative": ("Neg_si_", ["negative", "negetive", "negative datasets", "negative dataset", "negative voice"], ["Negative"]),
    "Neutral":  ("Neu_si_", ["neutral", "neutral dataset", "neutral voice"], ["Neutral"]),
}
VALID_EXTS = {".mp3", ".m4a", ".mp4", ".wav", ".ogg", ".flac"}


def find_category_dir(sp_dir: Path, cat_name: str) -> Optional[Path]:
    """Finds the speaker's audio folder for a sentiment category."""
    _, aliases, _ = CATEGORIES[cat_name]
    best: Optional[Path] = None
    best_cnt = -1
    for root, _, files in os.walk(sp_dir):
        rel = os.path.relpath(root, sp_dir).lower().replace("\\", "/")
        parts = rel.split("/")
        if any(any(a == p or a in p for a in aliases) for p in parts):
            aud_cnt = sum(1 for f in files if Path(f).suffix.lower() in VALID_EXTS)
            if aud_cnt > best_cnt:
                best_cnt = aud_cnt
                best = Path(root)
    return best


def load_excel_prompts(excel_path: Path) -> Dict[str, Dict[int, Tuple[str, str]]]:
    """Loads {sentiment: {serial_num: (sentence_id, text)}} from Excel."""
    wb = openpyxl.load_workbook(excel_path, data_only=True)
    prompts: Dict[str, Dict[int, Tuple[str, str]]] = {}
    for cat_name, (_, _, sheet_candidates) in CATEGORIES.items():
        ws = None
        for name in sheet_candidates:
            if name in wb.sheetnames:
                ws = wb[name]
                break
        if ws is None:
            raise KeyError(f"Sheet for '{cat_name}' not found in {excel_path}. Available: {wb.sheetnames}")
        cat_map: Dict[int, Tuple[str, str]] = {}
        for r in range(2, ws.max_row + 1):
            sid = ws.cell(r, 1).value
            txt = ws.cell(r, 2).value
            if sid and txt:
                cat_map[r - 1] = (str(sid).strip(), str(txt).strip())
        prompts[cat_name] = cat_map
    return prompts


def prepare_real_dataset(
    include_shefa: bool = False,
    output_dir: Optional[Path] = None,
) -> Path:
    excel_path = DATASET_ROOT / "Copy of Data Collect (group D).xlsx"
    if not excel_path.exists():
        raise FileNotFoundError(f"Excel file not found at: {excel_path}")

    target_dir = Path(output_dir) if output_dir else (PROJECT_ROOT / "data")
    target_dir.mkdir(parents=True, exist_ok=True)
    output_csv_path = target_dir / "bangla_multimodal_dataset.csv"

    print("=" * 78)
    print("   VOICE DATA SET -> MODEL TRAIN PREPARATION (ZERO DUPLICATION)")
    print("=" * 78)
    print(f"[Excel] Reading sentences from: {excel_path}")
    prompts = load_excel_prompts(excel_path)

    excluded = {"Model train", "__pycache__"}
    if not include_shefa:
        excluded.add("Sabekun Nahar Shefa")

    speakers = sorted(
        d.name for d in DATASET_ROOT.iterdir()
        if d.is_dir() and not d.name.startswith(".") and d.name not in excluded
    )
    print(f"[Speakers] Found {len(speakers)} speakers (include_shefa={include_shefa}): {speakers}")

    records: List[Dict[str, str]] = []
    missing_summary: Dict[str, int] = {}

    for sp in speakers:
        sp_dir = DATASET_ROOT / sp
        sp_count = 0
        sp_missing = 0
        for cat_name in ("Positive", "Negative", "Neutral"):
            prefix, _, _ = CATEGORIES[cat_name]
            cdir = find_category_dir(sp_dir, cat_name)
            if not cdir:
                print(f"  [Warning] Category '{cat_name}' directory not found for speaker '{sp}'")
                continue

            files_by_num: Dict[int, Path] = {}
            for f in sorted(cdir.iterdir()):
                if not f.is_file():
                    continue
                fl = f.name.lower()
                if fl.startswith(prefix.lower()) and f.suffix.lower() in VALID_EXTS:
                    num_part = f.stem[len(prefix):len(prefix) + 4]
                    if num_part.isdigit() and len(f.stem) == len(prefix) + 4:
                        n = int(num_part)
                        if n not in files_by_num:
                            files_by_num[n] = f

            for n in sorted(prompts[cat_name].keys()):
                sid, text_clean = prompts[cat_name][n]
                fpath = files_by_num.get(n)
                if fpath is None or not fpath.exists():
                    sp_missing += 1
                    continue

                rel_from_root = os.path.relpath(fpath, PROJECT_ROOT).replace("\\", "/")
                records.append({
                    "text": text_clean,
                    "audio_path": rel_from_root,
                    "sentiment": cat_name,
                    "speaker": sp,
                    "sentence_id": sid,
                })
                sp_count += 1

        missing_summary[sp] = sp_missing
        miss_note = f" (missing={sp_missing})" if sp_missing else ""
        print(f"  - {sp:<24s}: {sp_count:>4d} linked samples{miss_note}")

    df = pd.DataFrame(records, columns=["text", "audio_path", "sentiment", "speaker", "sentence_id"])
    df.to_csv(output_csv_path, index=False, encoding="utf-8")

    # Verify path resolution from PROJECT_ROOT
    all_exist = all((PROJECT_ROOT / p).exists() for p in df["audio_path"])
    print("\n" + "=" * 78)
    print(f"  Saved CSV : {output_csv_path}")
    print(f"  Total Rows: {len(df)} | Classes: {df['sentiment'].value_counts().to_dict()}")
    print(f"  Audio Links Verified: {'ALL EXIST ON DISK' if all_exist else 'SOME MISSING!'}")
    print("=" * 78)
    if not all_exist:
        raise RuntimeError("One or more resolved audio paths do not exist on disk.")
    return output_csv_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare Voice Data Set CSV without duplicating audio files.")
    parser.add_argument("--include_shefa", action="store_true", help="Also include Sabekun Nahar Shefa folder.")
    args = parser.parse_args()
    prepare_real_dataset(include_shefa=args.include_shefa)
