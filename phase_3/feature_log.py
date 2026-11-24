"""Phase 3 - feature log table + feature-file validation.

Reads what phase_3/extract_features.py writes (features/extract_log.csv + the .npy files) and
  * builds the "feature dim / extraction time / #params" table the plan asks for,
  * validates the .npy set (shapes, NaN, row alignment with split.csv, no leakage, same labels for every backbone).

Run it on the Kaggle output AND on the folder downloaded from the public link ("test download loads"):
    python phase_3/feature_log.py --features features --csv split.csv
    (or, in a notebook:  sys.path.insert(0, "phase_3"); import feature_log as FL)
"""
from __future__ import annotations

import sys
from pathlib import Path as _P
_HERE = str(_P(__file__).resolve().parent)          # flat imports, same style as extract_features.py
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from fruit_classes import AUG_SUFFIX, CLASS_TO_IDX, CLASSES, EXPECTED_DIM, SPLITS, TEAM_BACKBONES
from tables import to_latex, to_markdown

_NOT_BACKBONE = {"labels", "filenames"}


# ----------------------------------------------------------------------------- log table
def read_extract_log(features_dir="features") -> pd.DataFrame:
    """extract_log.csv is append-only (reruns add rows) -> keep the LAST row per (backbone, split)."""
    path = Path(features_dir) / "extract_log.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run phase_3/extract_features.py first")
    df = pd.read_csv(path)
    need = {"backbone", "split", "n", "dim", "params_m", "seconds"}
    if need - set(df.columns):
        raise ValueError(f"{path} is missing columns {need - set(df.columns)}")
    return df.drop_duplicates(["backbone", "split"], keep="last").reset_index(drop=True)


def feature_table(features_dir="features") -> pd.DataFrame:
    """One row per backbone: dim, params_m, n per split, seconds per split, total, images/sec, device."""
    log = read_extract_log(features_dir)
    rows = []
    for bb, g in log.groupby("backbone", sort=False):
        g = g.set_index("split")
        sec = {sp: float(g.loc[sp, "seconds"]) if sp in g.index else np.nan for sp in SPLITS}
        n = {sp: int(g.loc[sp, "n"]) if sp in g.index else 0 for sp in SPLITS}
        total_s = np.nansum(list(sec.values()))
        rows.append({"backbone": bb, "dim": int(g["dim"].iloc[0]), "params_m": float(g["params_m"].iloc[0]),
                     **{f"n_{sp}": n[sp] for sp in SPLITS}, **{f"sec_{sp}": sec[sp] for sp in SPLITS},
                     "sec_total": round(float(total_s), 1),
                     "img_per_sec": round(sum(n.values()) / total_s, 1) if total_s > 0 else np.nan,
                     "device": str(g["device"].iloc[0]) if "device" in g else ""})
    out = pd.DataFrame(rows).set_index("backbone")
    order = [b for b in TEAM_BACKBONES if b in out.index] + [b for b in out.index if b not in TEAM_BACKBONES]
    return out.loc[order]


def save_feature_table(features_dir="features", out_dir="reports"):
    t = feature_table(features_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "feature_summary.csv")
    (out / "feature_summary.md").write_text(to_markdown(t, floatfmt="{:.2f}"))
    (out / "feature_summary.tex").write_text(
        to_latex(t[["dim", "params_m", "sec_total", "img_per_sec"]], floatfmt="{:.1f}",
                 caption="Frozen backbones: feature dimension, parameters (M, head removed) and extraction time.",
                 label="tab:features"))
    return t


# ----------------------------------------------------------------------------- validation
@dataclass
class Report:
    errors: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    checked: list = field(default_factory=list)

    @property
    def ok(self):
        return not self.errors

    def __str__(self):
        lines = [f"checked: {', '.join(self.checked) or '-'}"]
        lines += [f"ERROR   {e}" for e in self.errors] + [f"warning {w}" for w in self.warnings]
        lines.append("=> OK" if self.ok else f"=> {len(self.errors)} PROBLEM(S) - fix before using these features")
        return "\n".join(lines)


def discover_backbones(features_dir) -> list:
    names = {p.stem[: -len("_train")] for p in Path(features_dir).glob("*_train.npy")}
    return sorted(names - _NOT_BACKBONE)


def _stem(filename: str) -> str:
    s = Path(filename).stem
    return s[: -len(AUG_SUFFIX)] if s.endswith(AUG_SUFFIX) else s


def validate_features(features_dir="features", csv_path=None, backbones=None, strict_dim=True) -> Report:
    """Check the .npy set. csv_path (split.csv) enables the row-alignment check against the real split."""
    root, rep = Path(features_dir), Report()
    err, warn = rep.errors.append, rep.warnings.append
    backbones = list(backbones) if backbones else discover_backbones(root)
    rep.checked = backbones
    if not backbones:
        err(f"no '<backbone>_train.npy' found in {root}")
        return rep

    # class map
    cm = root / "class_to_idx.json"
    if cm.exists():
        import json
        if json.loads(cm.read_text()) != CLASS_TO_IDX:
            err("class_to_idx.json differs from the 16 sorted classes in dataset.py")
    else:
        warn("class_to_idx.json missing")

    # extract log
    try:
        log = read_extract_log(root).set_index(["backbone", "split"])
    except (FileNotFoundError, ValueError) as e:
        log = None
        warn(f"extract log unusable ({e}); time/params table cannot be built")

    csv_df = None
    if csv_path:
        csv_df = pd.read_csv(csv_path)
        csv_df["split"] = csv_df["split"].str.strip().str.lower()

    labels, names = {}, {}
    for sp in SPLITS:
        lp, fp = root / f"labels_{sp}.npy", root / f"filenames_{sp}.npy"
        if not lp.exists():
            err(f"missing {lp.name}")
            continue
        y = np.load(lp)
        labels[sp] = y
        if y.ndim != 1 or not np.issubdtype(y.dtype, np.integer):
            err(f"{lp.name}: expected 1-D integer array, got {y.dtype} {y.shape}")
            continue
        if y.min() < 0 or y.max() >= len(CLASSES):
            err(f"{lp.name}: label outside 0..{len(CLASSES) - 1}")
        missing_cls = sorted(set(range(len(CLASSES))) - set(y.tolist()))
        if missing_cls:
            warn(f"{sp}: classes absent {[CLASSES[i] for i in missing_cls]}")
        if fp.exists():
            f = np.load(fp)
            names[sp] = f
            if len(f) != len(y):
                err(f"{fp.name}: {len(f)} names vs {len(y)} labels")
        else:
            warn(f"missing {fp.name} (cannot check row alignment)")

    # leakage guard on the saved rows
    if set(SPLITS) <= set(names):
        for sp in ("val", "test"):
            aug = [n for n in names[sp] if Path(str(n)).stem.endswith(AUG_SUFFIX)]
            if aug:
                err(f"{sp} contains {len(aug)} *_augmented rows, e.g. {aug[0]}")
        s = {sp: {_stem(n) for n in names[sp]} for sp in SPLITS}
        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
            inter = s[a] & s[b]
            if inter:
                err(f"LEAK: {len(inter)} source images in both {a} and {b}, e.g. {sorted(inter)[0]}")

    # alignment with split.csv
    if csv_df is not None:
        for sp in labels:
            rows = csv_df[csv_df["split"] == sp]
            if len(rows) != len(labels[sp]):
                err(f"{sp}: split.csv has {len(rows)} rows but labels_{sp}.npy has {len(labels[sp])}")
            elif sp in names and not np.array_equal(rows["filename"].to_numpy(dtype=str), names[sp].astype(str)):
                err(f"{sp}: filenames_{sp}.npy order differs from split.csv (rows would be misaligned)")
            elif not np.array_equal(rows["class"].map(CLASS_TO_IDX).to_numpy(), labels[sp]):
                err(f"{sp}: labels_{sp}.npy differ from split.csv classes")

    # per backbone
    for bb in backbones:
        for sp in SPLITS:
            p = root / f"{bb}_{sp}.npy"
            if not p.exists():
                err(f"missing {p.name}")
                continue
            X = np.load(p, mmap_mode="r")
            if X.ndim != 2:
                err(f"{p.name}: expected (N, D), got {X.shape}")
                continue
            if X.dtype != np.float32:
                warn(f"{p.name}: dtype {X.dtype} (extract_features writes float32)")
            if sp in labels and X.shape[0] != len(labels[sp]):
                err(f"{p.name}: {X.shape[0]} rows vs {len(labels[sp])} labels")
            Xa = np.asarray(X)
            if not np.isfinite(Xa).all():
                err(f"{p.name}: contains NaN/inf")
            zero_rows = int((~Xa.any(axis=1)).sum())
            if zero_rows:
                warn(f"{p.name}: {zero_rows} all-zero rows (failed batch / unreadable image?)")
            exp = EXPECTED_DIM.get(bb)
            if exp and X.shape[1] != exp:
                (err if strict_dim else warn)(f"{p.name}: dim {X.shape[1]} but BACKBONES expects {exp}")
            if log is not None and (bb, sp) in log.index:
                row = log.loc[(bb, sp)]
                if int(row["dim"]) != X.shape[1] or int(row["n"]) != X.shape[0]:
                    err(f"{p.name}: log says n={int(row['n'])}, dim={int(row['dim'])} but file is {X.shape}")
            elif log is not None:
                warn(f"{bb}/{sp}: not in extract_log.csv (time/params unknown)")
    return rep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", default="features")
    ap.add_argument("--csv", default="split.csv")
    ap.add_argument("--out", default="reports")
    ap.add_argument("--no-strict-dim", action="store_true")
    a = ap.parse_args()
    rep = validate_features(a.features, a.csv if Path(a.csv).exists() else None, strict_dim=not a.no_strict_dim)
    print(rep)
    try:
        print(save_feature_table(a.features, a.out).to_string())
        print(f"saved {a.out}/feature_summary.(csv|md|tex)")
    except Exception as e:
        print("feature table not built:", e)
    raise SystemExit(0 if rep.ok else 1)


if __name__ == "__main__":
    main()
