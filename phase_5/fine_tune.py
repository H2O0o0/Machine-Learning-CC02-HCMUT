"""Bonus (+5%): end-to-end fine-tuning of the best backbone, compared with the frozen-feature pipeline.

NOT RUN by the author (no torch / GPU where this was written) - run it once on Colab/Kaggle GPU and read the first
epoch's log before trusting it. Needs the IMAGES (root with 'Original Image/' and 'Custom_Augmentations/') and the repo's
phase_2/dataset.py + phase_3/extract_features.py (backbone builders + each backbone's own preprocessing).

    import sys; sys.path.insert(0, "phase_5")
    from fine_tune import fine_tune
    ft = fine_tune("vit_b16", "split.csv", "/content/datasets", out_dir="reports/finetune", epochs=6)
    ft -> {"backbone","accuracy","macro_f1","params_m","train_s","device","best_epoch"}

Protocol: train on the train split (with *_augmented rows), model selection on val macro-F1 (early stopping),
test split touched once at the end. Same metric code as Phase 5 (phase_5/evaluate.py).
"""
from __future__ import annotations

import sys
from pathlib import Path as _P
_HERE = _P(__file__).resolve().parent
for _d in (_HERE.parent / "phase_3", _HERE):                 # flat imports, like phase_3/extract_features.py
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))
_m = sys.modules.get("evaluate")
if _m is not None and _P(getattr(_m, "__file__", None) or "-").resolve() != (_HERE / "evaluate.py").resolve():
    del sys.modules["evaluate"]                              # a foreign 'evaluate' (HuggingFace) was imported first

import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate import compute_metrics, confusion, per_class_table
from fruit_classes import CLASSES

_ROOT = Path(__file__).resolve().parents[1]


def _phase_modules():
    for d in ("phase_2", "phase_3"):
        p = str(_ROOT / d)
        if p not in sys.path:
            sys.path.insert(0, p)
    import dataset as D          # noqa: E402  (phase_2/dataset.py)
    import extract_features as E  # noqa: E402  (phase_3/extract_features.py)
    return D, E


def _loader(ds, bs, shuffle, workers, seed):
    import torch
    from torch.utils.data import DataLoader
    g = torch.Generator().manual_seed(seed)
    return DataLoader(ds, batch_size=bs, shuffle=shuffle, num_workers=workers, generator=g,
                      pin_memory=torch.cuda.is_available())


def _predict(net, loader, device):
    import torch
    net.eval()
    out = []
    with torch.no_grad():
        for x, _ in loader:
            out.append(net(x.to(device, non_blocking=True)).argmax(1).cpu().numpy())
    return np.concatenate(out)


def fine_tune(backbone, csv_path, root, out_dir="reports/finetune", epochs=6, batch_size=32, lr_backbone=1e-4,
              lr_head=1e-3, weight_decay=0.01, patience=2, num_workers=2, include_aug=True, seed=42, device=None):
    import torch
    from torch import nn
    from torch.utils.data import Subset
    from torchvision import transforms as T

    D, E = _phase_modules()
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    build, dim = E.BACKBONES[backbone]
    body, eval_tf = build()
    net = nn.Sequential(body, nn.Linear(dim, len(CLASSES))).to(device)
    train_tf = T.Compose([T.RandomHorizontalFlip(), T.ColorJitter(0.2, 0.2, 0.1), eval_tf])

    def make(split, tf):
        ds = D.FruitDataset(csv_path, root, split, transform=tf)
        if split == "train" and not include_aug:
            ds = Subset(ds, [i for i, p in enumerate(ds.paths) if not D.is_augmented(Path(p).name)])
        return ds

    tr = _loader(make("train", train_tf), batch_size, True, num_workers, seed)
    va = _loader(make("val", eval_tf), batch_size, False, num_workers, seed)
    te = _loader(make("test", eval_tf), batch_size, False, num_workers, seed)
    y_val = np.array(D.FruitDataset(csv_path, root, "val").labels)
    y_test = np.array(D.FruitDataset(csv_path, root, "test").labels)

    opt = torch.optim.AdamW([{"params": body.parameters(), "lr": lr_backbone},
                             {"params": net[1].parameters(), "lr": lr_head}], weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    hist, best_f1, best_state, best_ep, bad = [], -1.0, None, 0, 0
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        net.train()
        tot, n = 0.0, 0
        for x, y in tr:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=use_amp):
                loss = loss_fn(net(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += loss.item() * len(y)
            n += len(y)
        sched.step()
        mv = compute_metrics(y_val, _predict(net, va, device))
        hist.append({"epoch": ep, "train_loss": tot / n, "val_accuracy": mv["accuracy"], "val_macro_f1": mv["macro_f1"],
                     "elapsed_s": round(time.perf_counter() - t0, 1)})
        print(hist[-1])
        if mv["macro_f1"] > best_f1:
            best_f1, best_ep, bad = mv["macro_f1"], ep, 0
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in net.state_dict().items()})
        else:
            bad += 1
            if bad > patience:
                break
    train_s = time.perf_counter() - t0

    net.load_state_dict(best_state)
    p_te = _predict(net, te, device)                 # test touched once
    m = compute_metrics(y_test, p_te)
    out = {"backbone": backbone, **m, "params_m": round(sum(p.numel() for p in net.parameters()) / 1e6, 2),
           "train_s": round(train_s, 1), "device": device, "best_epoch": best_ep, "epochs_run": len(hist),
           "val_macro_f1": best_f1}
    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)
    (od / "finetune_result.json").write_text(json.dumps(out, indent=2))
    pd.DataFrame(hist).to_csv(od / "finetune_history.csv", index=False)
    np.save(od / f"pred_{backbone}_finetune.npy", p_te)
    np.save(od / "cm_finetune.npy", confusion(y_test, p_te))
    per_class_table(y_test, p_te).to_csv(od / "finetune_per_class.csv", index=False)
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--csv", default="split.csv")
    ap.add_argument("--root", required=True, help="folder with 'Original Image/' and 'Custom_Augmentations/'")
    ap.add_argument("--out", default="reports/finetune")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch_size", type=int, default=32)
    a = ap.parse_args()
    print(fine_tune(a.backbone, a.csv, a.root, a.out, a.epochs, a.batch_size))
