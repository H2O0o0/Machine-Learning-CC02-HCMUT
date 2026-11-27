"""Public feature archive download, integrity verification, and loader for Phase 3 .npy embeddings.

Usage in Phase 4 downstream classification notebooks/scripts:
    from load_features import load_backbone_features

    X_train, y_train, X_val, y_val, X_test, y_test, class_to_idx = load_backbone_features("vit_b16")
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import pandas as pd

# Public Google Drive share URL for extracted_features.zip
GDRIVE_PUBLIC_LINK = "https://drive.google.com/file/d/1BiTQENGUgjEOqZrlz_QDL9ocS6w6V52e/view?usp=drive_link"
DEFAULT_CACHE_DIR = Path("data_features")

# Synchronized team backbones (3 main + 1 optional)
MAIN_BACKBONES: Dict[str, int] = {
    "vit_b16": 768,
    "mobilenet_v2": 1280,
    "efficientnet_b0": 1280,
}
OPTIONAL_BACKBONES: Dict[str, int] = {
    "resnet50": 2048,
}
ALL_BACKBONES: Dict[str, int] = {**MAIN_BACKBONES, **OPTIONAL_BACKBONES}

EXPECTED_SPLITS: Dict[str, int] = {
    "train": 4444,
    "val": 466,
    "test": 504,
}
NUM_CLASSES = 16


def extract_gdrive_file_id(url_or_id: str) -> str:
    """Extract the Google Drive file ID from a share URL or return the ID as-is."""
    value = url_or_id.strip()
    if not value or "PASTE_YOUR_" in value:
        raise ValueError("Please provide a valid public Google Drive share URL or file ID.")

    patterns = [
        r"/file/d/([a-zA-Z0-9_-]+)",
        r"[?&]id=([a-zA-Z0-9_-]+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, value)
        if match:
            return match.group(1)
    return value


def download_and_extract_features(
    source: str = GDRIVE_PUBLIC_LINK,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    force_download: bool = False,
) -> Path:
    """Download extracted_features.zip from a public Drive link and extract it locally."""
    cache_path = Path(cache_dir)
    features_root = cache_path / "features"

    if features_root.exists() and not force_download:
        return features_root

    file_id = extract_gdrive_file_id(source)
    cache_path.mkdir(parents=True, exist_ok=True)
    zip_path = cache_path / "extracted_features.zip"

    if not zip_path.exists() or force_download:
        if importlib.util.find_spec("gdown") is None:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U", "gdown"])
        subprocess.check_call(["gdown", "--id", file_id, "-O", str(zip_path), "--fuzzy"])

    if not zip_path.exists() or zip_path.stat().st_size == 0:
        raise RuntimeError(
            f"Download failed or produced an empty file at {zip_path}. "
            "Check that Drive sharing is set to 'Anyone with the link (Viewer)'."
        )

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(cache_path)

    if not features_root.exists():
        raise FileNotFoundError(f"Expected extracted directory not found: {features_root}")

    return features_root


def verify_all_features(
    features_root: str | Path,
    backbones: Optional[Iterable[str]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Validate shapes, dtypes, finiteness, and cross-backbone label alignment."""
    root = Path(features_root)
    target_backbones = list(backbones) if backbones is not None else list(MAIN_BACKBONES.keys())

    ref_labels: Dict[str, np.ndarray] = {}
    ref_classes: Optional[Dict[str, int]] = None
    audit_rows = []

    for backbone in target_backbones:
        if backbone not in ALL_BACKBONES:
            raise ValueError(f"Unknown backbone '{backbone}'. Valid options: {list(ALL_BACKBONES.keys())}")

        expected_dim = ALL_BACKBONES[backbone]
        b_dir = root / backbone
        if not b_dir.exists():
            raise FileNotFoundError(f"Missing backbone directory: {b_dir}")

        classes_path = b_dir / "classes.json"
        with open(classes_path, "r", encoding="utf-8") as f:
            class_map = json.load(f)

        if len(class_map) != NUM_CLASSES:
            raise ValueError(f"Expected {NUM_CLASSES} classes in {classes_path}, got {len(class_map)}.")

        if ref_classes is None:
            ref_classes = class_map
        elif class_map != ref_classes:
            raise ValueError(f"Class mapping mismatch detected in {classes_path}.")

        for split, expected_n in EXPECTED_SPLITS.items():
            x_path = b_dir / f"X_{split}.npy"
            y_path = b_dir / f"y_{split}.npy"

            X = np.load(x_path)
            y = np.load(y_path)

            assert X.shape == (expected_n, expected_dim), (
                f"Shape mismatch at {x_path}: got {X.shape}, expected {(expected_n, expected_dim)}."
            )
            assert X.dtype == np.float32, f"Dtype mismatch at {x_path}: got {X.dtype}, expected float32."
            assert np.isfinite(X).all(), f"Non-finite values (NaN or Inf) detected in {x_path}."

            assert y.shape == (expected_n,), f"Shape mismatch at {y_path}: got {y.shape}, expected {(expected_n,)}."
            assert y.dtype == np.int64, f"Dtype mismatch at {y_path}: got {y.dtype}, expected int64."
            assert set(np.unique(y).tolist()) == set(range(NUM_CLASSES)), f"Incomplete class indices in {y_path}."

            if split not in ref_labels:
                ref_labels[split] = y
            else:
                assert np.array_equal(ref_labels[split], y), f"Label mismatch across backbones for split '{split}'."

            audit_rows.append({
                "backbone": backbone,
                "split": split,
                "X_shape": str(X.shape),
                "X_dtype": str(X.dtype),
                "y_shape": str(y.shape),
                "min": round(float(X.min()), 4),
                "max": round(float(X.max()), 4),
                "mean": round(float(X.mean()), 4),
                "status": "PASS",
            })

    summary_path = root / "extraction_summary.csv"
    df_summary = pd.read_csv(summary_path) if summary_path.exists() else pd.DataFrame()
    if not df_summary.empty:
        df_summary = df_summary[df_summary["backbone"].isin(target_backbones)].reset_index(drop=True)

    return df_summary, pd.DataFrame(audit_rows)


def load_backbone_features(
    backbone: str,
    source: str = GDRIVE_PUBLIC_LINK,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    force_download: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, int]]:
    """Load (X_train, y_train, X_val, y_val, X_test, y_test, class_to_idx) for a given backbone."""
    if backbone not in ALL_BACKBONES:
        raise ValueError(f"Unknown backbone '{backbone}'. Valid options: {list(ALL_BACKBONES.keys())}")

    features_root = download_and_extract_features(
        source=source,
        cache_dir=cache_dir,
        force_download=force_download,
    )
    b_dir = features_root / backbone

    X_train = np.load(b_dir / "X_train.npy")
    y_train = np.load(b_dir / "y_train.npy")
    X_val = np.load(b_dir / "X_val.npy")
    y_val = np.load(b_dir / "y_val.npy")
    X_test = np.load(b_dir / "X_test.npy")
    y_test = np.load(b_dir / "y_test.npy")

    with open(b_dir / "classes.json", "r", encoding="utf-8") as f:
        class_to_idx = json.load(f)

    return X_train, y_train, X_val, y_val, X_test, y_test, class_to_idx


def main() -> None:
    parser = argparse.ArgumentParser(description="Download, verify, and test loading Phase 3 .npy features.")
    parser.add_argument("--source", default=GDRIVE_PUBLIC_LINK, help="Public Google Drive URL or file ID")
    parser.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR), help="Local cache directory")
    parser.add_argument("--force", action="store_true", help="Force re-download archive")
    args = parser.parse_args()

    features_root = download_and_extract_features(
        source=args.source,
        cache_dir=args.cache_dir,
        force_download=args.force,
    )
    _, df_audit = verify_all_features(features_root, backbones=MAIN_BACKBONES.keys())
    print(df_audit.to_string(index=False))

    for b_name in MAIN_BACKBONES:
        X_tr, _, X_va, _, X_te, _, cls_map = load_backbone_features(
            backbone=b_name,
            source=args.source,
            cache_dir=args.cache_dir,
        )
        print(
            f"[LOADED] {b_name:<15} | "
            f"X_train={X_tr.shape}, X_val={X_va.shape}, X_test={X_te.shape} | "
            f"num_classes={len(cls_map)}"
        )


if __name__ == "__main__":
    main()
