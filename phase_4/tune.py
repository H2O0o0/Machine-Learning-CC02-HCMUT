"""Phase 4: tune hyperparameters on VAL, freeze the final config per (backbone, classifier).

Uses the group's classifiers.py (DEFAULT_PARAM_GRIDS, train_and_evaluate). For every grid point:
fit on TRAIN, score on VAL; the best macro-F1 wins (ties: the first grid point). Writes
    params/{backbone}_{clf}.json     final config (what phase 5 trains with)
    params/tuning_log.csv            every grid point tried (the hyperparameter table)
The TEST arrays are loaded by load_backbone_features but never used here.

Features: classifiers.load_backbone_features wants features/<backbone>/X_{split}.npy, y_{split}.npy, classes.json.
phase_3/extract_features.py writes features/<backbone>_{split}.npy, labels_{split}.npy, class_to_idx.json,
so this script copies them into the first layout when needed (ensure_layout).

    python phase_4/tune.py --backbone mobilenet_v2
    python phase_4/tune.py --backbone vit_b16 --clf svm lr
    python phase_4/tune.py --backbone mobilenet_v2 --quick       # small grid, for a smoke test
"""
import argparse
import json
import shutil
from pathlib import Path

import pandas as pd
from sklearn.model_selection import ParameterGrid

try:
    from .classifiers import (DEFAULT_PARAM_GRIDS, load_backbone_features, resolve_classifier_key,
                              train_and_evaluate)
except ImportError:
    from classifiers import (DEFAULT_PARAM_GRIDS, load_backbone_features, resolve_classifier_key,
                             train_and_evaluate)

ROOT = Path(__file__).resolve().parent.parent
FEATURES_DIR = ROOT / "features"
PARAMS_DIR = ROOT / "params"

QUICK_GRIDS = {
    "lr": {"C": [0.1, 1.0, 10.0], "class_weight": ["balanced"]},
    "svm": {"C": [1.0, 10.0], "kernel": ["rbf"], "gamma": ["scale"], "class_weight": ["balanced"]},
    "rf": {"n_estimators": [200], "max_depth": [None, 40], "min_samples_leaf": [1], "class_weight": ["balanced"]},
}


def ensure_layout(features_dir, backbone):
    """Copy the flat extract_features.py output into features/<backbone>/X_*.npy, y_*.npy, classes.json."""
    fd = Path(features_dir)
    dest = fd / backbone
    pairs = [(fd / f"{backbone}_{s}.npy", dest / f"X_{s}.npy") for s in ("train", "val", "test")]
    pairs += [(fd / f"labels_{s}.npy", dest / f"y_{s}.npy") for s in ("train", "val", "test")]
    pairs += [(fd / "class_to_idx.json", dest / "classes.json")]
    if not any(src.exists() for src, _ in pairs):
        if (dest / "X_train.npy").exists():
            return dest                                     # already in the classifier layout
        raise FileNotFoundError(f"no features for '{backbone}' in {fd}: run phase_3/extract_features.py first")
    dest.mkdir(parents=True, exist_ok=True)
    for src, dst in pairs:
        if src.exists() and (not dst.exists() or src.stat().st_mtime > dst.stat().st_mtime):
            shutil.copy2(src, dst)
    return dest


def grid_points(grid):
    """Grid points without duplicates: gamma has no effect for a linear SVM, so it is collapsed."""
    seen, out = set(), []
    for p in ParameterGrid(grid):
        p = dict(p)
        if p.get("kernel") == "linear" and "gamma" in p:
            p["gamma"] = "scale"
        k = json.dumps(p, sort_keys=True)
        if k not in seen:
            seen.add(k); out.append(p)
    return out


def tune(backbone, clf, bundle, grid=None, params_dir=PARAMS_DIR):
    """Grid-search one classifier on val. Returns (best_record, rows). Saves {backbone}_{clf}.json."""
    key = resolve_classifier_key(clf)
    rows = []
    for p in grid_points(grid or DEFAULT_PARAM_GRIDS[key]):
        res = train_and_evaluate(key, bundle["X_train"], bundle["y_train"], bundle["X_val"], bundle["y_val"],
                                 class_names=bundle["class_names"], **p)
        rows.append({"backbone": backbone, "clf": key, "params": json.dumps(p, sort_keys=True),
                     "val_macro_f1": res["macro_f1"], "val_acc": res["accuracy"],
                     "val_balanced_acc": res["balanced_accuracy"], "train_seconds": round(res["train_time_sec"], 1)})
        print(f"  {backbone}/{key} {p}: val macro-F1 {res['macro_f1']:.4f} ({res['train_time_sec']:.0f}s)", flush=True)
    best = max(rows, key=lambda r: r["val_macro_f1"])
    record = {"backbone": backbone, "clf": key, "params": json.loads(best["params"]),
              "val_macro_f1": round(best["val_macro_f1"], 4), "val_acc": round(best["val_acc"], 4)}
    params_dir = Path(params_dir); params_dir.mkdir(parents=True, exist_ok=True)
    (params_dir / f"{backbone}_{key}.json").write_text(json.dumps(record, indent=2))
    return record, rows


def append_log(params_dir, rows):
    """One row per (backbone, clf, params): re-running a (backbone, clf) replaces its old rows."""
    path = Path(params_dir) / "tuning_log.csv"
    new = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path)
        done = set(zip(new["backbone"], new["clf"]))
        old = old[[(b, c) not in done for b, c in zip(old["backbone"], old["clf"])]]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False)


def main(backbone, clfs=None, features_dir=FEATURES_DIR, params_dir=PARAMS_DIR, quick=False):
    ensure_layout(features_dir, backbone)
    bundle = load_backbone_features(backbone, features_dir=features_dir)
    all_rows = []
    for clf in clfs or ("lr", "svm", "rf"):
        key = resolve_classifier_key(clf)
        best, rows = tune(backbone, key, bundle, QUICK_GRIDS[key] if quick else None, params_dir)
        all_rows += rows
        append_log(params_dir, rows)                      # saved after each classifier, so a crash loses nothing
        print(f"=> {backbone}/{key} best {best['params']} val macro-F1 {best['val_macro_f1']}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--clf", nargs="+", default=None, help="lr svm rf (aliases accepted)")
    ap.add_argument("--features_dir", default=str(FEATURES_DIR))
    ap.add_argument("--params_dir", default=str(PARAMS_DIR))
    ap.add_argument("--quick", action="store_true", help="small grid for a smoke test, not for the final config")
    a = ap.parse_args()
    main(a.backbone, a.clf, a.features_dir, a.params_dir, a.quick)