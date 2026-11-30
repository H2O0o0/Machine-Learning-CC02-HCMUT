"""Recreate the offline *_augmented train images listed in split.csv, deterministically.

Same augmentation as phase 1 (phase_1/Duplicate+Augment+Split.ipynb), kept as is:
    transforms.RandomRotation(degrees=[0, 180])  -> angle uniform in [0, 180], NEAREST, no expand, black fill
    saved as '<stem>_augmented.jpg' with PIL's default JPEG settings, only for rows of the TRAIN split.
torchvision's RandomRotation on a PIL image just calls PIL's Image.rotate(angle, resample=NEAREST), so that call
is used directly here (no torch needed).

What is new (improvements only):
  * seeded: the angle comes from the filename (crc32), so the same file gets the same angle on every run/machine
    (the phase-1 notebook is unseeded, so re-running it gives different pixels);
  * leak guard: every augmented row must be in train AND its source original must be a train row;
  * idempotent: existing files are skipped (--overwrite to redo).
The Mendeley 'Augmented Image' folder is NOT a substitute: its files are not linked to a source image.

    python phase_1/make_augmented.py --root /tmp/fruit_data --csv split.csv
    -> <root>/Custom_Augmentations/<class>/<stem>_augmented.jpg
"""
import argparse
import random
import zlib
from pathlib import Path

import pandas as pd
from PIL import Image

ORIGINAL_DIRS = ("Original Image", "Original Images", "Original")
AUG_DIR = "Custom_Augmentations"
SUF = "_augmented"


def _find_original(root: Path, cls: str, name: str):
    for d in ORIGINAL_DIRS:
        p = root / d / cls / name
        if p.is_file():
            return p
    p = root / cls / name
    return p if p.is_file() else None


def make_augmented(root, csv_path, overwrite=False):
    root = Path(root)
    df = pd.read_csv(csv_path)
    df["stem"] = df["filename"].map(lambda f: Path(f).stem)
    aug = df[df["stem"].str.endswith(SUF)]
    train_orig = set(zip(df[(df["split"] == "train") & ~df["stem"].str.endswith(SUF)]["class"],
                         df[(df["split"] == "train") & ~df["stem"].str.endswith(SUF)]["filename"]))
    made = skipped = 0
    for r in aug.itertuples():
        assert r.split == "train", f"augmented row outside train: {r.filename}"
        src_name = r.stem[: -len(SUF)] + ".jpg"
        assert (r._2, src_name) in train_orig, f"source of {r.filename} is not a train original"  # leak guard
        dst = root / AUG_DIR / r._2 / r.filename
        if dst.exists() and not overwrite:
            skipped += 1
            continue
        src = _find_original(root, r._2, src_name)
        if src is None:
            raise FileNotFoundError(f"original not found for {r.filename}: {src_name} under {root}")
        angle = random.Random(zlib.crc32(r.filename.encode())).uniform(0, 180)   # phase 1: degrees=[0, 180]
        with Image.open(src) as im:
            out = im.rotate(angle, resample=Image.NEAREST)                       # = RandomRotation on a PIL image
        dst.parent.mkdir(parents=True, exist_ok=True)
        out.save(dst)                                                            # PIL default JPEG, like phase 1
        made += 1
    print(f"[make_augmented] made {made}, already there {skipped}, total augmented rows {len(aug)}")
    return made + skipped


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--csv", default="split.csv")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    make_augmented(a.root, a.csv, a.overwrite)
