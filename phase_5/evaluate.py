"""Phase 5 - test-set evaluation of every backbone x classifier.

    import sys; sys.path.insert(0, "phase_5")
    from evaluate import run_grid
    res = run_grid("features", classifiers=("lr", "svm", "rf"), out_dir="reports/results")
    res.summary      # one row per (backbone, classifier): acc, macro P/R/F1, 95% CI, fit/predict s, dim, params, extract s
    res.per_class    # precision / recall / F1 / support per class
    res.cms          # {(backbone, clf): 16x16 confusion matrix (rows = true)}

Protocol: classifier fitted on TRAIN only (refit="train"; val metrics reported for reference) with the Phase 4 final
config; the test split is used once, here. refit="train+val" refits on train+val instead.
CLI:  python phase_5/evaluate.py --features features --out reports/results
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

import argparse
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

import clf_adapter
from feature_log import discover_backbones, feature_table
from fruit_classes import CLASS_TO_IDX, CLASSES, FRUITS, SPLITS, TEAM_BACKBONES, fruit_of, is_fresh_idx
from tables import to_latex, to_markdown

K = len(CLASSES)
LABELS = list(range(K))


# ----------------------------------------------------------------------------- metrics
def load_split_features(features_dir, backbone, splits=SPLITS):
    root, out = Path(features_dir), {}
    for sp in splits:
        X = np.load(root / f"{backbone}_{sp}.npy")
        y = np.load(root / f"labels_{sp}.npy").astype(np.int64)
        if len(X) != len(y):
            raise ValueError(f"{backbone}_{sp}.npy has {len(X)} rows but labels_{sp}.npy has {len(y)}")
        out[sp] = (X.astype(np.float32, copy=False), y)
    return out


def to_int_labels(p) -> np.ndarray:
    """Phase 4 may return class names or floats; metrics need int indices into CLASSES."""
    p = np.asarray(p)
    if p.ndim == 2 and p.shape[1] == K:                      # probabilities / decision scores
        p = p.argmax(1)
    if p.dtype.kind in "USO":
        return np.array([CLASS_TO_IDX[str(v)] for v in p], dtype=np.int64)
    return p.astype(np.int64)


def compute_metrics(y, p) -> dict:
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, labels=LABELS, average="macro", zero_division=0)
    wf1 = precision_recall_fscore_support(y, p, labels=LABELS, average="weighted", zero_division=0)[2]
    return {"accuracy": float(accuracy_score(y, p)), "macro_precision": float(pr), "macro_recall": float(rc),
            "macro_f1": float(f1), "weighted_f1": float(wf1)}


def per_class_table(y, p) -> pd.DataFrame:
    pr, rc, f1, sup = precision_recall_fscore_support(y, p, labels=LABELS, average=None, zero_division=0)
    return pd.DataFrame({"class": CLASSES, "precision": pr, "recall": rc, "f1": f1, "support": sup.astype(int)})


def confusion(y, p) -> np.ndarray:
    return confusion_matrix(y, p, labels=LABELS)


def macro_f1_from_cm(cm) -> float:
    tp = np.diag(cm).astype(float)
    denom = 2 * tp + (cm.sum(0) - tp) + (cm.sum(1) - tp)
    return float(np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0).mean())


def _cm_batch(y, p, idx):
    return np.bincount((y[idx] * K + p[idx]).ravel(), minlength=K * K)  # single resample


def bootstrap_macro_f1(y, p, n_boot=500, seed=0):
    """95% percentile CI of macro-F1 by resampling test images."""
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        vals[b] = macro_f1_from_cm(_cm_batch(y, p, idx).reshape(K, K))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def paired_bootstrap_diff(y, pa, pb, n_boot=1000, seed=0) -> dict:
    """macro-F1(a) - macro-F1(b) on the SAME resampled test images. 'sig' = 95% CI excludes 0."""
    y, pa, pb = np.asarray(y), np.asarray(pa), np.asarray(pb)
    rng = np.random.default_rng(seed)
    d = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        d[b] = macro_f1_from_cm(_cm_batch(y, pa, idx).reshape(K, K)) - macro_f1_from_cm(_cm_batch(y, pb, idx).reshape(K, K))
    lo, hi = float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
    point = macro_f1_from_cm(confusion(y, pa)) - macro_f1_from_cm(confusion(y, pb))
    return {"diff": float(point), "lo": lo, "hi": hi, "sig": bool(lo > 0 or hi < 0)}


def decompose_errors(y, p) -> dict:
    """Split the 16-class error into 'which fruit' vs 'fresh or rotten'."""
    y, p = np.asarray(y), np.asarray(p)
    fruit_id = np.array([FRUITS.index(fruit_of(i)) for i in range(K)])
    fresh = np.array([is_fresh_idx(i) for i in range(K)])
    fruit_ok, state_ok = fruit_id[y] == fruit_id[p], fresh[y] == fresh[p]
    wrong = y != p
    n_err = int(wrong.sum())
    return {"n": int(len(y)), "n_err": n_err, "fruit_acc": float(fruit_ok.mean()), "state_acc": float(state_ok.mean()),
            "err_state_only": int((wrong & fruit_ok & ~state_ok).sum()),     # right fruit, wrong fresh/rotten
            "err_fruit_only": int((wrong & ~fruit_ok & state_ok).sum()),     # wrong fruit, right state
            "err_both": int((wrong & ~fruit_ok & ~state_ok).sum())}


# ----------------------------------------------------------------------------- grid
@dataclass
class Results:
    summary: pd.DataFrame
    per_class: pd.DataFrame
    y_test: np.ndarray
    preds: dict = field(default_factory=dict)
    cms: dict = field(default_factory=dict)
    feature_table: pd.DataFrame | None = None
    out_dir: Path | None = None
    errors: list = field(default_factory=list)       # (backbone, classifier, message) when on_error='skip'
    meta: dict = field(default_factory=dict)

    @property
    def best(self):
        return self.summary.loc[self.summary["macro_f1"].idxmax()]


def _fit_eval(name, params, data, refit, seed):
    Xtr, ytr = data["train"]
    if refit == "train+val":
        Xtr, ytr = np.vstack([Xtr, data["val"][0]]), np.concatenate([ytr, data["val"][1]])
    est, src = clf_adapter.build(name, params, seed=seed)
    t0 = time.perf_counter()
    est.fit(Xtr, ytr)
    fit_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    p_te = to_int_labels(est.predict(data["test"][0]))
    pred_s = time.perf_counter() - t1
    p_va = to_int_labels(est.predict(data["val"][0])) if refit == "train" else None
    return p_te, p_va, fit_s, pred_s, src


def run_grid(features_dir="features", backbones=None, classifiers=("lr", "svm", "rf"), params="auto",
             out_dir="reports/results", refit="train", seed=42, bootstrap=500, verbose=True, on_error="raise") -> Results:
    """params: 'auto' (params/ or phase_4/params/ or classifiers.py constants) | folder | json file | dict.
    on_error: 'raise' (default, a broken Phase 4 must not go unnoticed) | 'skip' (record in res.errors, go on)."""
    if refit not in ("train", "train+val"):
        raise ValueError("refit must be 'train' or 'train+val'")
    feats = Path(features_dir)
    if backbones is None:
        found = discover_backbones(feats)
        backbones = [b for b in TEAM_BACKBONES if b in found] + [b for b in found if b not in TEAM_BACKBONES]
    cfg = clf_adapter.load_final_params(params)
    try:
        ft = feature_table(feats)
    except Exception as e:                      # log missing -> still evaluate, dim/time columns stay empty
        ft = None
        if verbose:
            print("feature table unavailable:", e)
    y_test = np.load(feats / "labels_test.npy").astype(np.int64)

    rows, pcs, preds, cms, errors = [], [], {}, {}, []
    for bb in backbones:
        data = load_split_features(feats, bb)
        for name in classifiers:
            name = clf_adapter.canon(name)
            used = clf_adapter.params_for(cfg, bb, name)
            try:
                p_te, p_va, fit_s, pred_s, src = _fit_eval(name, used, data, refit, seed)
            except Exception as e:                  # noqa: BLE001
                if on_error == "raise":
                    raise
                errors.append((bb, name, f"{type(e).__name__}: {e}"))
                if verbose:
                    print(f"{bb:16s} {name:4s} FAILED {type(e).__name__}: {e}")
                continue
            m = compute_metrics(y_test, p_te)
            lo, hi = bootstrap_macro_f1(y_test, p_te, bootstrap, seed) if bootstrap else (np.nan, np.nan)
            mv = compute_metrics(data["val"][1], p_va) if p_va is not None else {}
            row = {"backbone": bb, "classifier": name, **m, "f1_ci_lo": lo, "f1_ci_hi": hi,
                   "val_accuracy": mv.get("accuracy", np.nan), "val_macro_f1": mv.get("macro_f1", np.nan),
                   "fit_s": round(fit_s, 2), "predict_s": round(pred_s, 3),
                   "dim": data["train"][0].shape[1], "params_m": np.nan, "extract_s": np.nan,
                   "clf_source": src, "refit": refit, "params_used": json.dumps(used, sort_keys=True)}
            if ft is not None and bb in ft.index:
                row["params_m"], row["extract_s"] = float(ft.loc[bb, "params_m"]), float(ft.loc[bb, "sec_total"])
            rows.append(row)
            pc = per_class_table(y_test, p_te)
            pc.insert(0, "classifier", name)
            pc.insert(0, "backbone", bb)
            pcs.append(pc)
            preds[(bb, name)] = p_te
            cms[(bb, name)] = confusion(y_test, p_te)
            if verbose:
                print(f"{bb:16s} {name:4s} acc={m['accuracy']:.4f} macroF1={m['macro_f1']:.4f} "
                      f"[{lo:.3f},{hi:.3f}] fit={fit_s:.1f}s  ({src})")
    if not rows:
        raise RuntimeError(f"no (backbone, classifier) finished: {errors}")
    res = Results(pd.DataFrame(rows), pd.concat(pcs, ignore_index=True), y_test, preds, cms, ft, None, errors)
    res.meta = {"classifier_source": sorted(set(res.summary["clf_source"])), "refit": refit, "seed": seed,
                "bootstrap": bootstrap, "backbones": list(backbones), "classifiers": [clf_adapter.canon(c) for c in classifiers],
                "final_config": cfg, "errors": errors}
    if out_dir:
        save_results(res, out_dir)
    return res


# ----------------------------------------------------------------------------- save / load / tables
def save_results(res: Results, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    res.out_dir = out
    res.summary.to_csv(out / "results_summary.csv", index=False)
    res.per_class.to_csv(out / "per_class.csv", index=False)
    np.save(out / "y_test.npy", res.y_test)
    (out / "run_meta.json").write_text(json.dumps(res.meta, indent=2, default=str))
    for (bb, name), p in res.preds.items():
        np.save(out / f"pred_{bb}_{name}.npy", p)
    return out


def load_results(out_dir) -> Results:
    out = Path(out_dir)
    summary, pc = pd.read_csv(out / "results_summary.csv"), pd.read_csv(out / "per_class.csv")
    y = np.load(out / "y_test.npy")
    preds = {(r.backbone, r.classifier): np.load(out / f"pred_{r.backbone}_{r.classifier}.npy")
             for r in summary.itertuples()}
    cms = {k: confusion(y, p) for k, p in preds.items()}
    return Results(summary, pc, y, preds, cms, None, out)


def save_tables(res: Results, out_dir=None):
    """results_summary.md/.tex (+ per_class_best.md/.tex): paste/\\input into the report."""
    out = Path(out_dir or res.out_dir or "reports/results")
    out.mkdir(parents=True, exist_ok=True)
    s = res.summary.copy()
    s["classifier"] = s["classifier"].map(lambda c: clf_adapter.DISPLAY.get(c, c))
    main = s[["backbone", "classifier", "accuracy", "macro_precision", "macro_recall", "macro_f1"]]
    eff = s[["backbone", "classifier", "dim", "params_m", "extract_s", "fit_s", "predict_s"]]
    piv = res.summary.pivot(index="backbone", columns="classifier", values="macro_f1")
    piv = piv.loc[[b for b in res.summary["backbone"].unique()]]
    piv.columns = [clf_adapter.DISPLAY.get(c, c) for c in piv.columns]
    md = ("### Test macro-F1 (backbone x classifier)\n\n" + to_markdown(piv, floatfmt="{:.4f}", highlight="max")
          + "\n\n### Test metrics\n\n" + to_markdown(main, floatfmt="{:.4f}", index=False, highlight="max")
          + "\n\n### Cost (dim, params in M, extraction s, fit s, predict s)\n\n"
          + to_markdown(eff, floatfmt="{:.2f}", index=False) + "\n")
    (out / "results_summary.md").write_text(md)
    (out / "results_main.tex").write_text(to_latex(
        main, caption="Test-set metrics of every backbone and classifier (best per column in bold).",
        label="tab:results", floatfmt="{:.3f}", index=False, highlight="max"))
    (out / "results_cost.tex").write_text(to_latex(
        eff, caption="Feature dimension, backbone parameters (M), extraction time and classifier cost (s).",
        label="tab:cost", floatfmt="{:.2f}", index=False))
    b = res.best
    pcb = res.per_class[(res.per_class["backbone"] == b["backbone"]) & (res.per_class["classifier"] == b["classifier"])]
    pcb = pcb[["class", "precision", "recall", "f1", "support"]]
    (out / "per_class_best.md").write_text(to_markdown(pcb, floatfmt="{:.3f}", index=False))
    (out / "per_class_best.tex").write_text(to_latex(
        pcb, caption=f"Per-class test metrics of the best model ({b['backbone']} + {b['classifier']}).",
        label="tab:perclass", floatfmt="{:.3f}", index=False))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", default="features")
    ap.add_argument("--out", default="reports/results")
    ap.add_argument("--params", default="auto")
    ap.add_argument("--classifiers", nargs="+", default=["lr", "svm", "rf"])
    ap.add_argument("--refit", default="train", choices=["train", "train+val"])
    ap.add_argument("--bootstrap", type=int, default=500)
    ap.add_argument("--skip-errors", action="store_true", help="keep going if one classifier fails")
    a = ap.parse_args()
    res = run_grid(a.features, classifiers=a.classifiers, params=a.params, out_dir=a.out,
                   refit=a.refit, bootstrap=a.bootstrap, on_error="skip" if a.skip_errors else "raise")
    save_tables(res)
    print(f"saved -> {a.out}")


if __name__ == "__main__":
    main()
