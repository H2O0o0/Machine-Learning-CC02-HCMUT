"""Shared feature-extraction template: frozen backbone -> .npy files. Works with dataset.py (FruitDataset).

For every split it writes (name pattern ``{model}_{split}.npy``):
    features/{backbone}_{split}.npy    float32 (N, D)
    features/labels_{split}.npy        int64   (N,)   index in dataset.CLASSES (16 classes)
    features/filenames_{split}.npy     str     (N,)   row order, for alignment checks
    features/class_to_idx.json         shared class map
    features/extract_log.csv           one row per run: backbone, split, n, dim, params, seconds, device

Each backbone uses its OWN preprocessing (weights.transforms() / timm config), not the shared
build_transforms() of dataset.py.

Run (from the folder that holds dataset.py and this file):
    python extract_features.py --backbone mobilenet_v2 --csv split.csv --root datasets
From a notebook:
    from extract_features import run          # or: from modules.extract_features import run
    run("vit_b16_tv", csv_path="split.csv", root="datasets")

Add a backbone: write a builder returning (model_without_head, transform) and register it in
BACKBONES with its expected feature dim. ``seconds`` in the log includes image decoding.
On Windows with num_workers>0 call run() under ``if __name__ == "__main__":``.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import models

import sys
_PH2 = str(Path(__file__).resolve().parent.parent / "phase_2")      # dataset.py lives in ../phase_2
if _PH2 not in sys.path:
    sys.path.insert(0, _PH2)
from dataset import AUGMENTED_DIRS, CLASS_TO_IDX, ORIGINAL_DIRS, SPLITS, FruitDataset, is_augmented


def _torchvision(builder, weights_enum, head_attr):
    """torchvision model + its own preprocessing; replace the classifier head by Identity."""
    def build():
        weights = weights_enum.IMAGENET1K_V1
        model = builder(weights=weights)
        setattr(model, head_attr, nn.Identity())
        return model, weights.transforms()
    return build


def _timm_vit():
    import timm
    model = timm.create_model("vit_base_patch16_224.augreg_in21k_ft_in1k", pretrained=True, num_classes=0)
    print("timm weights:", model.pretrained_cfg.get("hf_hub_id"))      # check it is not a stale name
    cfg = timm.data.resolve_data_config({}, model=model)
    return model, timm.data.create_transform(**cfg)


# name: (builder, expected feature dim)
BACKBONES = {
    "mobilenet_v2": (_torchvision(models.mobilenet_v2, models.MobileNet_V2_Weights, "classifier"), 1280),
    "efficientnet_b0": (_torchvision(models.efficientnet_b0, models.EfficientNet_B0_Weights, "classifier"), 1280),
    "resnet50": (_torchvision(models.resnet50, models.ResNet50_Weights, "fc"), 2048),
    "swin_t": (_torchvision(models.swin_t, models.Swin_T_Weights, "head"), 768),
    "vit_b16_tv": (_torchvision(models.vit_b_16, models.ViT_B_16_Weights, "heads"), 768),   # ImageNet-1k only
    "vit_b16": (_timm_vit, 768),                                                           # timm, ImageNet-21k -> 1k
}


def make_dataset(csv_path, root, split, transform, include_aug=True):
    """FruitDataset that returns (image, label, path); optionally without the *_augmented rows.

    With include_aug=False the file check runs only on the rows that are kept, so you can
    extract features from a dataset that only has the original images (no AUGMENTED_DIR).
    """
    ds = FruitDataset(csv_path, root, split, transform=transform, return_path=True,
                      check_files=include_aug)
    if include_aug:
        return ds
    keep = [i for i, p in enumerate(ds.paths) if not is_augmented(Path(p).name)]
    missing = [ds.paths[i] for i in keep if not Path(ds.paths[i]).is_file()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} original file(s) in split={split!r} not found, e.g. {missing[0]}. "
            f"Check `root`: it should contain one of {list(ORIGINAL_DIRS)} or the class folders."
        )
    return Subset(ds, keep)


@torch.no_grad()
def extract(model, loader, device):
    """Return (features (N, D) float32, labels (N,), filenames list) in loader order."""
    model.eval().to(device)
    feats, labels, names = [], [], []
    for x, y, paths in loader:
        out = model(x.to(device, non_blocking=True))
        if out.ndim != 2:
            raise ValueError(f"expected (B, D) features, got {tuple(out.shape)}: is the head removed?")
        feats.append(out.float().cpu().numpy())
        labels.append(y.numpy())
        names += [Path(p).name for p in paths]
    return np.concatenate(feats), np.concatenate(labels), names


def _save_checked(path, array):
    """Save; if the file already exists (written by another backbone) it must be identical."""
    if path.exists():
        if not np.array_equal(np.load(path), array):
            raise ValueError(f"{path.name} differs from the one on disk: different split.csv or include_aug?")
    else:
        np.save(path, array)


def _save_checked_json(path, obj):
    if path.exists():
        if json.loads(path.read_text()) != obj:
            raise ValueError(f"{path.name} differs from the one on disk")
    else:
        path.write_text(json.dumps(obj, indent=2))


def save_features(out_dir, backbone, split, feats, labels, names):
    """Write both layouts the downstream phases read:

    features/{backbone}_{split}.npy          flat (phase_3 notebooks / load_features.py)
    features/{backbone}/X_{split}.npy        per-backbone (phase_4 tune.py / classifiers.py)
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / f"{backbone}_{split}.npy", feats)
    _save_checked(out_dir / f"labels_{split}.npy", labels)
    _save_checked(out_dir / f"filenames_{split}.npy", np.array(names, dtype=str))

    b_dir = out_dir / backbone
    b_dir.mkdir(parents=True, exist_ok=True)
    np.save(b_dir / f"X_{split}.npy", feats)
    _save_checked(b_dir / f"y_{split}.npy", labels)


def _log(out_dir, row):
    path = out_dir / "extract_log.csv"
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def run(backbone, csv_path, root, out_dir="features", batch_size=64, num_workers=2,
        include_aug=True, device=None, splits=SPLITS):
    if backbone not in BACKBONES:
        raise ValueError(f"unknown backbone {backbone!r}, choose from {sorted(BACKBONES)}")
    build, dim = BACKBONES[backbone]
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(out_dir)

    model, transform = build()
    n_params = sum(p.numel() for p in model.parameters())

    for split in splits:
        ds = make_dataset(csv_path, root, split, transform, include_aug)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                            pin_memory=torch.cuda.is_available())
        t0 = time.perf_counter()
        feats, labels, names = extract(model, loader, device)
        seconds = time.perf_counter() - t0
        if feats.shape[1] != dim:
            raise ValueError(f"{backbone}: expected {dim}-d features, got {feats.shape[1]}")

        save_features(out_dir, backbone, split, feats, labels, names)
        _save_checked_json(out_dir / "class_to_idx.json", CLASS_TO_IDX)
        _save_checked_json(out_dir / backbone / "classes.json", CLASS_TO_IDX)
        _log(out_dir, {"backbone": backbone, "split": split, "n": len(ds), "dim": feats.shape[1],
                       "params_m": round(n_params / 1e6, 2), "seconds": round(seconds, 1), "device": device})
        print(f"{backbone}/{split}: {feats.shape} in {seconds:.1f}s")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backbone", required=True, choices=sorted(BACKBONES))
    p.add_argument("--csv", default="split.csv")
    p.add_argument("--root", default="data", help="folder containing the image folders ('Original Image/', 'Augmented Image/', ...)")
    p.add_argument("--out_dir", default="features")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--no_aug", action="store_true", help="leave the *_augmented train images out")
    a = p.parse_args()
    run(a.backbone, a.csv, a.root, a.out_dir, a.batch_size, a.num_workers, include_aug=not a.no_aug)