"""Shared Dataset/DataLoader for the fruit fresh/rotten task.

Reads split.csv produced by the phase-1 split notebook. Expected columns:
    filename, class, background, split
(an optional `path` column, relative to `root`, overrides the path rules below)

Path rules (relative to `root`, i.e. the folder that holds the image folders):
    original image   -> <root>/Original Image/<class>/<filename>
    *_augmented.*    -> <root>/Custom_Augmentations/<class>/<filename>

Datasets that keep both kinds in ONE folder are also supported, because every row is looked up
in this order and the first existing file wins:
    <root>/<Original Image|Custom_Augmentations>/<class>/<filename>
    <root>/<class>/<filename>                      (flat: one folder per class)
    <root>/*/<class>/<filename>                    (one unknown folder level, e.g. <root>/Dataset/...)
So a single 'Original Image' folder that also holds the *_augmented files just works.

Usage:
    from modules.dataset import build_dataloaders, CLASSES
    loaders = build_dataloaders("split.csv", "data", batch_size=32)
    for x, y in loaders["train"]: ...

Sanity check:
    python -m modules.dataset --csv split.csv --root data
"""

import re
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

# Fixed, sorted -> class index never depends on csv row order or the machine.
CLASSES = sorted(
    f"{state}{fruit}"
    for state in ("Fresh", "Rotten")
    for fruit in ("Apple", "Banana", "Grape", "Guava", "Jujube", "Orange", "Pomegranate", "Strawberry")
)
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

SPLITS = ("train", "val", "test")
ORIGINAL_DIR = "Original Image"
AUGMENTED_DIR = "Custom_Augmentations"
# Folder names seen in the wild: the dataset zip of this assignment uses 'Augmented Image'.
ORIGINAL_DIRS = (ORIGINAL_DIR, "Original Images", "Original")
AUGMENTED_DIRS = (AUGMENTED_DIR, "Augmented Image", "Augmented Images", "Augmented")
AUG_SUFFIX = "_augmented"

# All 4 backbones (MobileNetV2, EfficientNet-B0, ResNet50, ViT-B/16) are ImageNet-pretrained.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def is_augmented(filename: str) -> bool:
    return Path(filename).stem.endswith(AUG_SUFFIX)


def explicit_candidates(row, root: Path):
    """Places a row is expected to live, most likely first (no disk access)."""
    if "path" in row and isinstance(row["path"], str) and row["path"]:
        return [root / row["path"]]
    cls, name = row["class"], row["filename"]
    first, other = (AUGMENTED_DIRS, ORIGINAL_DIRS) if is_augmented(name) else (ORIGINAL_DIRS, AUGMENTED_DIRS)
    out = []
    for folder in (*first, *other):
        p = root / folder / cls / name
        if p not in out:
            out.append(p)
    out.append(root / cls / name)  # flat layout: <root>/<class>/<filename>
    return out


_INDEX_CACHE = {}
_WARNED = set()

_IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _natural(name: str):
    """'FreshApple (10).jpg' sorts after 'FreshApple (9).jpg'."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def _norm(name: str) -> str:
    """'Fresh Apple' -> 'freshapple', 'FreshApple (1)_augmented' -> 'freshapple1augmented'."""
    return "".join(ch for ch in name.lower() if ch.isalnum())


def _base_key(stem: str) -> str:
    """Normalised name without the _augmented suffix, so named/numbered copies still match."""
    if stem.lower().endswith(AUG_SUFFIX):
        stem = stem[: -len(AUG_SUFFIX)]
    return _norm(stem)


def _file_index(root: Path):
    """Files under root, indexed three ways, for layouts/naming the rules above don't cover.

    exact: (class folder name, filename) -> path
    base : (class folder name, name without _augmented, no extension) -> [paths]
    Built at most once per root, and only when a row could not be found the normal way.
    """
    if root in _INDEX_CACHE:
        return _INDEX_CACHE[root]
    exact, base = {}, {}
    if root.is_dir():
        for p in root.rglob("*"):
            if not (p.is_file() and p.suffix.lower() in _IMG_EXTS):
                continue
            folder = _norm(p.parent.name)                      # class folder
            exact.setdefault((folder, p.name), p)
            base.setdefault((folder, _base_key(p.stem)), []).append(p)
    _INDEX_CACHE[root] = (exact, base)
    return exact, base


def _kind(path: Path, root: Path):
    """Which folder the file sits in: 'aug', 'orig' or 'other' (flat layout / unknown folder)."""
    parent = path.parent.parent
    if parent == root:
        return "other"
    name = parent.name
    if name in AUGMENTED_DIRS:
        return "aug"
    if name in ORIGINAL_DIRS:
        return "orig"
    return "other"


def resolve_path(row, root: Path) -> Path:
    root = Path(root)
    candidates = explicit_candidates(row, root)
    for p in candidates:
        if p.is_file():
            return p

    # Fallbacks: unknown folder naming, class folder spelled differently ('Fresh Apple'), or
    # augmented files named without the _augmented suffix / with another extension.
    exact, base = _file_index(root)
    cls, name = _norm(row["class"]), row["filename"]
    hit = exact.get((cls, name)) or exact.get((cls, name.lower()))
    if hit is not None:
        return hit

    aug = is_augmented(row["filename"])
    paths = base.get((cls, _base_key(Path(row["filename"]).stem)), [])
    fitting = [p for p in paths if _kind(p, root) in (("aug", "other") if aug else ("orig", "other"))]
    if len(fitting) == 1:
        return fitting[0]
    if not aug and len(paths) == 1:
        return paths[0]
    # An augmented row must never fall back to the original image: leave it unresolved so that
    # load_split_df assigns a real augmented file of the same class instead of dropping the copy.
    return candidates[0]


def _class_dir(root: Path, names, cls):
    """root/<one of names>/<folder whose name matches cls> (tolerates 'Fresh Apple' vs 'FreshApple')."""
    for folder in names:
        d = root / folder
        if not d.is_dir():
            continue
        for sub in sorted(p for p in d.iterdir() if p.is_dir()):
            if _norm(sub.name) == _norm(cls):
                return sub
    return None


def _assign_augmented_by_class(df, root: Path, used: set):
    """Point *_augmented rows whose file does not exist at a real file of the SAME CLASS.

    Some versions of this dataset ship an 'Augmented Image/<Class>/' folder whose files are
    numbered as a flat sequence ('FreshBanana (1..740).jpg'), so the '_augmented' names in
    split.csv do not exist and the source image of each file is unknowable. In that case we
    assign them class by class, in natural filename order, deterministically.
    """
    fixed, details = 0, []
    for cls, grp in df[df["is_aug"]].groupby("class", sort=True):
        todo = [i for i in grp.index if not Path(df.at[i, "abs_path"]).is_file()]
        if not todo:
            continue
        d = _class_dir(root, AUGMENTED_DIRS, cls)
        files = []
        if d is not None:
            files = sorted((p for p in d.iterdir() if p.is_file() and p.suffix.lower() in _IMG_EXTS),
                           key=lambda p: _natural(p.name))
        files = [p for p in files if str(p) not in used]
        if not files:
            continue
        todo = sorted(todo, key=lambda i: _natural(df.at[i, "filename"]))
        for i, p in zip(todo, files):
            df.at[i, "abs_path"] = p
            used.add(str(p))
            fixed += 1
        details.append(f"{cls} {min(len(todo), len(files))}/{len(todo)}")
    return fixed, details


def load_split_df(csv_path, root) -> pd.DataFrame:
    """Read split.csv, validate it, and add `abs_path` + `label` columns."""
    root = Path(root)
    df = pd.read_csv(csv_path)

    missing = {"filename", "class", "split"} - set(df.columns)
    if missing:
        raise ValueError(f"{csv_path} is missing columns: {missing}")

    df["split"] = df["split"].str.strip().str.lower()
    df["class"] = df["class"].str.strip()

    bad_split = set(df["split"]) - set(SPLITS)
    if bad_split:
        raise ValueError(f"Unknown split values: {bad_split}")
    bad_class = set(df["class"]) - set(CLASSES)
    if bad_class:
        raise ValueError(f"Unknown classes (not in CLASSES): {bad_class}")

    df["abs_path"] = [resolve_path(r, root) for r in df.to_dict("records")]
    df["is_aug"] = df["filename"].map(is_augmented)
    df["label"] = df["class"].map(CLASS_TO_IDX)

    if df.loc[df["is_aug"], "abs_path"].map(lambda p: not Path(p).is_file()).any():
        used = {str(p) for p in df["abs_path"] if Path(p).is_file()}
        fixed, details = _assign_augmented_by_class(df, root, used)
        if fixed and (str(root), "aug") not in _WARNED:
            _WARNED.add((str(root), "aug"))
            print(f"[dataset] {fixed} augmented row(s) matched by CLASS, not by filename "
                  f"(the '*{AUG_SUFFIX}' names in split.csv do not exist on disk). "
                  f"Assigned in order from: {', '.join(details)}.\n"
                  f"[dataset] the true source image of each assigned file is unknown, so some may "
                  f"be augmentations of val/test originals: a strict leakage check cannot be "
                  f"applied to them. Use --no_aug for a guaranteed-clean split.")
    return df


class FruitDataset(Dataset):
    """One split of split.csv. Returns (image, label) or (image, label, path)."""

    def __init__(self, csv_path, root, split, transform=None, return_path=False, check_files=True):
        """`augmented` tells which rows (by csv filename) are the *_augmented ones."""
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
        df = load_split_df(csv_path, root)
        df = df[df["split"] == split].reset_index(drop=True)
        if df.empty:
            raise ValueError(f"No rows for split={split!r} in {csv_path}")

        if check_files:
            missing = [p for p in df["abs_path"] if not p.is_file()]
            if missing:
                n_aug = sum(1 for i in df.index if df.at[i, "is_aug"] and not Path(df.at[i, "abs_path"]).is_file())
                try:
                    found = sorted(p.name + "/" for p in Path(root).iterdir() if p.is_dir())
                except OSError:
                    found = []
                raise FileNotFoundError(
                    f"{len(missing)} file(s) in split={split!r} not found under {root}: "
                    f"{n_aug} augmented + {len(missing) - n_aug} original, e.g. {missing[0]}.\n"
                    f"  folders found in root: {found or 'none'}\n"
                    f"  accepted layouts: any of {list(ORIGINAL_DIRS)} for original images, "
                    f"any of {list(AUGMENTED_DIRS)} for the *_augmented ones, "
                    f"or one folder per class ('<class>/<file>').\n"
                    f"  fixes: point `root` at the folder that holds the class folders, "
                    f"or extract features without the augmented rows (--no_aug).\n"
                    f"  if the folder exists, the filenames differ: check them with"
                    f"  dir \"{Path(root) / AUGMENTED_DIRS[1] if n_aug else Path(root) / ORIGINAL_DIR}\"."
                )

        self.split = split
        self.paths = [str(p) for p in df["abs_path"]]
        self.augmented = df["is_aug"].tolist()
        self.labels = df["label"].tolist()
        self.transform = transform
        self.return_path = return_path

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        path = self.paths[i]
        with Image.open(path) as img:
            img = img.convert("RGB")  # guards against grayscale / RGBA / palette images
        if self.transform is not None:
            img = self.transform(img)
        if self.return_path:
            return img, self.labels[i], path
        return img, self.labels[i]


def build_transforms(split, img_size=224, augment=True):
    """Train: light online aug (offline aug already adds a rotated copy). Val/test/features: deterministic."""
    normalize = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    if split == "train" and augment:
        return transforms.Compose([
            transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
            transforms.ToTensor(),
            normalize,
        ])
    return transforms.Compose([
        transforms.Resize(int(round(img_size / 0.875))),  # 224 -> 256
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        normalize,
    ])


def _seed_worker(worker_id):
    import random

    import numpy as np

    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def build_dataloaders(csv_path, root, batch_size=32, img_size=224, num_workers=2,
                      augment=True, return_path=False, seed=42, splits=SPLITS):
    """Return {split: DataLoader}. Only train is shuffled.

    augment=False -> train uses the deterministic eval transform (use this for feature extraction).
    On Windows with num_workers>0, call this under `if __name__ == "__main__":`.
    """
    loaders = {}
    for split in splits:
        ds = FruitDataset(
            csv_path, root, split,
            transform=build_transforms(split, img_size, augment),
            return_path=return_path,
        )
        is_train = split == "train" and augment
        g = torch.Generator().manual_seed(seed)
        loaders[split] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=is_train,
            drop_last=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=num_workers > 0,
            worker_init_fn=_seed_worker,
            generator=g,
        )
    return loaders


# ----------------------------------------------------------------------------- sanity check

def sanity_check(csv_path, root, batch_size=8, img_size=224, save_grid=None):
    df = load_split_df(csv_path, root)

    print("== counts (split x class) ==")
    table = pd.crosstab(df["class"], df["split"], margins=True, margins_name="All")
    print(table.reindex(columns=[*SPLITS, "All"], fill_value=0))
    print("\n== ratio ==")
    print((df["split"].value_counts(normalize=True).reindex(SPLITS) * 100).round(1).to_string())
    orig = df[~df["filename"].map(is_augmented)]
    print("\n== ratio on original images only ==")
    print((orig["split"].value_counts(normalize=True).reindex(SPLITS) * 100).round(1).to_string())

    print("\n== leakage checks ==")
    # 1. same file in more than one split
    per_file = df.groupby("abs_path")["split"].nunique()
    multi = per_file[per_file > 1]
    print(f"files in >1 split: {len(multi)}")

    # 2. augmented images must stay in train, and their source image must be in train too
    aug = df[df["filename"].map(is_augmented)]
    aug_not_train = aug[aug["split"] != "train"]
    print(f"augmented rows outside train: {len(aug_not_train)}")

    src_key = lambda r: (r["class"], Path(r["filename"]).stem)
    split_of = {src_key(r): r["split"] for r in orig.to_dict("records")}
    leaked = []
    for r in aug.to_dict("records"):
        key = (r["class"], Path(r["filename"]).stem[: -len(AUG_SUFFIX)])
        src_split = split_of.get(key)
        if src_split is not None and src_split != "train":
            leaked.append((r["filename"], src_split))
    print(f"augmented images whose source is in val/test: {len(leaked)}")

    # 3. missing files
    missing = [p for p in df["abs_path"] if not p.is_file()]
    print(f"missing files: {len(missing)}" + (f" (e.g. {missing[0]})" if missing else ""))

    ok = not (len(multi) or len(aug_not_train) or leaked or missing)
    print("=> OK" if ok else "=> FIX THE ISSUES ABOVE")
    if missing:
        return ok

    print("\n== one batch per split ==")
    loaders = build_dataloaders(csv_path, root, batch_size=batch_size, img_size=img_size, num_workers=0)
    for split, loader in loaders.items():
        x, y = next(iter(loader))
        assert x.shape[1:] == (3, img_size, img_size), x.shape
        assert y.min() >= 0 and y.max() < len(CLASSES), y
        print(f"{split:5s} x={tuple(x.shape)} dtype={x.dtype} range=[{x.min():.2f}, {x.max():.2f}] y={y.tolist()}")

    if save_grid:
        from torchvision.utils import save_image
        mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
        x, _ = next(iter(loaders["train"]))
        save_image((x * std + mean).clamp(0, 1), save_grid, nrow=4)
        print(f"saved augmented train grid -> {save_grid}")
    return ok


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="split.csv")
    p.add_argument("--root", default="data", help="folder containing 'Original Image/' and 'Custom_Augmentations/'")
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--save-grid", default=None, help="e.g. train_grid.png")
    a = p.parse_args()
    raise SystemExit(0 if sanity_check(a.csv, a.root, img_size=a.img_size, save_grid=a.save_grid) else 1)
