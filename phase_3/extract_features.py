"""Shared feature-extraction template: backbone without head -> .npy per split.

Examples:
    # ImageNet-pretrained backbone, no fine-tuning
    python -m modules.extract_features --backbone resnet50 --csv split.csv --root data

    # your fine-tuned checkpoint (state_dict of the full model with a 16-class head)
    python -m modules.extract_features --backbone vit_b_16 --ckpt params/vit_b_16_best.pt

Output (default features/<backbone>[_<ckpt name>]/):
    X_train.npy  (N, D) float32    y_train.npy  (N,) int64    paths_train.txt
    ... same for val / test ...
    meta.json    backbone, feat_dim, img_size, classes, ckpt
"""

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchvision import models

from modules.dataset import CLASSES, build_dataloaders

# name -> (constructor, default ImageNet weights, attribute holding the classifier head, feature dim)
BACKBONES = {
    "mobilenet_v2":    (models.mobilenet_v2,    "IMAGENET1K_V2", "classifier", 1280),
    "efficientnet_b0": (models.efficientnet_b0, "IMAGENET1K_V1", "classifier", 1280),
    "resnet50":        (models.resnet50,        "IMAGENET1K_V2", "fc",         2048),
    "vit_b_16":        (models.vit_b_16,        "IMAGENET1K_V1", "heads",      768),
}


def build_backbone(name, ckpt=None):
    """Return (model with head replaced by Identity, feat_dim)."""
    if name not in BACKBONES:
        raise ValueError(f"backbone must be one of {list(BACKBONES)}")
    ctor, imagenet_weights, head_attr, feat_dim = BACKBONES[name]

    if ckpt is None:
        model = ctor(weights=imagenet_weights)
    else:
        # Same architecture as training: 16-class head, then load the fine-tuned weights.
        model = ctor(weights=None, num_classes=len(CLASSES))
        state = torch.load(ckpt, map_location="cpu")
        state = state.get("model_state_dict", state.get("state_dict", state))
        state = {k.removeprefix("module."): v for k, v in state.items()}  # saved from DataParallel
        model.load_state_dict(state)

    setattr(model, head_attr, nn.Identity())  # drop the head -> output = pooled features
    return model, feat_dim


@torch.inference_mode()
def extract(model, loader, device):
    feats, labels, paths = [], [], []
    for x, y, p in loader:
        f = model(x.to(device, non_blocking=True))
        feats.append(f.float().cpu().numpy())
        labels.append(y.numpy())
        paths.extend(p)
    return np.concatenate(feats), np.concatenate(labels).astype(np.int64), paths


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, feat_dim = build_backbone(args.backbone, args.ckpt)
    model.eval().to(device)  # eval: BatchNorm uses running stats, Dropout off

    # augment=False -> every split (train included) uses the deterministic resize + center crop,
    # not shuffled, so row i of X matches line i of paths.txt.
    loaders = build_dataloaders(
        args.csv, args.root, batch_size=args.batch_size, img_size=args.img_size,
        num_workers=args.num_workers, augment=False, return_path=True,
    )

    tag = args.backbone + (f"_{Path(args.ckpt).stem}" if args.ckpt else "")
    out = Path(args.out or f"features/{tag}")
    out.mkdir(parents=True, exist_ok=True)

    for split, loader in loaders.items():
        X, y, paths = extract(model, loader, device)
        assert X.shape == (len(loader.dataset), feat_dim), (X.shape, feat_dim)
        np.save(out / f"X_{split}.npy", X)
        np.save(out / f"y_{split}.npy", y)
        (out / f"paths_{split}.txt").write_text("\n".join(paths), encoding="utf-8")
        print(f"{split:5s} X={X.shape} y={y.shape}")

    meta = {
        "backbone": args.backbone, "feat_dim": feat_dim, "img_size": args.img_size,
        "ckpt": args.ckpt, "csv": str(args.csv), "classes": CLASSES,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"saved -> {out}")


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--backbone", required=True, choices=list(BACKBONES))
    p.add_argument("--ckpt", default=None, help="fine-tuned state_dict (.pt); omit for ImageNet weights")
    p.add_argument("--csv", default="split.csv")
    p.add_argument("--root", default="data")
    p.add_argument("--out", default=None)
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=2)
    main(p.parse_args())
