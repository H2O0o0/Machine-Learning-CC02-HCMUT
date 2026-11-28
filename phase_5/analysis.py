"""Phase 5 - analysis tables and the auto-filled Discussion draft.

draft_discussion(res) writes English prose with every number taken from the results; sentences that need a human
interpretation are left as [TODO ...] so nobody reports an unargued explanation.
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

import numpy as np
import pandas as pd

import clf_adapter
from evaluate import Results, decompose_errors, paired_bootstrap_diff
from fruit_classes import CLASSES

FAMILY = {"mobilenet_v2": "CNN", "efficientnet_b0": "CNN", "resnet50": "CNN",
          "vit_b16": "Transformer", "vit_b16_tv": "Transformer", "swin_t": "Transformer"}


def pivot(summary: pd.DataFrame, metric="macro_f1") -> pd.DataFrame:
    p = summary.pivot(index="backbone", columns="classifier", values=metric)
    return p.loc[list(summary["backbone"].unique())]


def best_per_backbone(summary: pd.DataFrame) -> pd.DataFrame:
    return summary.loc[summary.groupby("backbone", sort=False)["macro_f1"].idxmax()].reset_index(drop=True)


def tradeoff_table(summary: pd.DataFrame) -> pd.DataFrame:
    """Best classifier of each backbone + the cost columns the plan asks for."""
    b = best_per_backbone(summary)
    top = b["macro_f1"].max()
    out = b[["backbone", "classifier", "macro_f1", "accuracy", "dim", "params_m", "extract_s", "fit_s"]].copy()
    out["rel_f1"] = out["macro_f1"] / top
    out["family"] = out["backbone"].map(FAMILY).fillna("?")
    return out.set_index("backbone")


def top_confusions(cm: np.ndarray, k=8) -> list:
    sup = cm.sum(1)
    pairs = [(int(cm[i, j]), i, j) for i in range(len(cm)) for j in range(len(cm)) if i != j and cm[i, j] > 0]
    pairs.sort(reverse=True)
    return [{"true": CLASSES[i], "pred": CLASSES[j], "count": c, "rate": c / sup[i] if sup[i] else 0.0}
            for c, i, j in pairs[:k]]


def compare_finetune(summary: pd.DataFrame, ft: dict) -> pd.DataFrame:
    """Frozen-feature pipeline (best classifier per backbone) vs the fine-tuned model (dict from fine_tune.fine_tune)."""
    rows = [{"pipeline": f"{r.backbone} + {r.classifier} (frozen)", "accuracy": r.accuracy, "macro_f1": r.macro_f1,
             "trainable_params_m": 0.0, "train_s": r.fit_s + (r.extract_s if pd.notna(r.extract_s) else 0.0)}
            for r in best_per_backbone(summary).itertuples()]
    rows.append({"pipeline": f"{ft['backbone']} fine-tuned (end-to-end)", "accuracy": ft["accuracy"],
                 "macro_f1": ft["macro_f1"], "trainable_params_m": ft["params_m"], "train_s": ft["train_s"]})
    return pd.DataFrame(rows)


def _pct(x):
    return f"{100 * x:.1f}%"


def draft_discussion(res: Results, finetune: dict | None = None) -> str:
    s = res.summary
    best = res.best
    worst = s.loc[s["macro_f1"].idxmin()]
    n_test = len(res.y_test)
    L = []

    def add(t):
        if t.startswith(" ") and L:          # continuation of the previous paragraph
            L[-1] += t
        else:
            L.append(t)
    add("# Discussion (auto-generated draft - every number comes from reports/results; edit the wording)\n")
    if (s["clf_source"] == "fallback").any():
        add("> **WARNING:** some rows were produced with the fallback classifiers (Phase 4 `classifiers.py` not found), "
            "so hyper-parameters are NOT the tuned ones. Do not report these numbers.\n")

    # --- overview
    add("## 1. Overall results\n")
    add(f"Across {len(s)} backbone x classifier combinations the best test macro-F1 is **{best['macro_f1']:.3f}** "
        f"(95% bootstrap CI {best['f1_ci_lo']:.3f}-{best['f1_ci_hi']:.3f}; accuracy {best['accuracy']:.3f}) with "
        f"**{best['backbone']} + {clf_adapter.DISPLAY.get(best['classifier'], best['classifier'])}**; the weakest is "
        f"{worst['backbone']} + {clf_adapter.DISPLAY.get(worst['classifier'], worst['classifier'])} "
        f"({worst['macro_f1']:.3f}). The test set has {n_test} images (about {n_test // 16} per class); the half-width of the best "
        f"model's 95% CI is {100 * (best['f1_ci_hi'] - best['f1_ci_lo']) / 2:.1f} macro-F1 points, so smaller gaps between "
        f"models should not be over-interpreted.\n")

    # --- classifier effect
    add("## 2. Effect of the classifier\n")
    mean_clf = s.groupby("classifier")["macro_f1"].mean().sort_values(ascending=False)
    add("Mean macro-F1 over backbones: " + ", ".join(
        f"{clf_adapter.DISPLAY.get(c, c)} {v:.3f}" for c, v in mean_clf.items()) + ".")
    wins = s.loc[s.groupby("backbone")["macro_f1"].idxmax(), "classifier"].value_counts()
    add(" The best classifier per backbone is " + ", ".join(
        f"{clf_adapter.DISPLAY.get(c, c)} ({n}x)" for c, n in wins.items()) + ".")
    spread_clf = float((s.groupby("backbone")["macro_f1"].max() - s.groupby("backbone")["macro_f1"].min()).mean())
    bb_best = s.groupby("backbone")["macro_f1"].max()
    spread_bb = float(bb_best.max() - bb_best.min())
    add(f" Within one backbone the classifier choice changes macro-F1 by {spread_clf:.3f} on average, whereas the gap "
        f"between the best and the worst backbone (each with its best classifier) is {spread_bb:.3f}: "
        f"{'the backbone matters more than the classifier' if spread_bb > spread_clf else 'the classifier matters about as much as the backbone'}.\n")
    add("[TODO interpretation: why LR/SVM/RF rank this way - relate to feature dimension, linear separability of frozen "
        "features, class_weight and the Phase 4 tuned hyper-parameters.]\n")

    # --- backbone effect
    add("## 3. Effect of the backbone\n")
    bb = best_per_backbone(s).sort_values("macro_f1", ascending=False)
    add("Ranking by best macro-F1: " + ", ".join(f"{r.backbone} {r.macro_f1:.3f}" for r in bb.itertuples()) + ".")
    fam = {r.backbone: FAMILY.get(r.backbone, "?") for r in bb.itertuples()}
    cnn = bb[[fam[b] == "CNN" for b in bb["backbone"]]]
    trf = bb[[fam[b] == "Transformer" for b in bb["backbone"]]]
    if len(cnn) and len(trf):
        c, t = cnn.iloc[0], trf.iloc[0]
        d = paired_bootstrap_diff(res.y_test, res.preds[(t["backbone"], t["classifier"])],
                                  res.preds[(c["backbone"], c["classifier"])])
        verdict = ("a statistically distinguishable difference" if d["sig"]
                   else f"not distinguishable from sampling noise on {n_test} test images")
        add(f" The best Transformer ({t['backbone']}, {t['macro_f1']:.3f}) vs the best CNN ({c['backbone']}, "
            f"{c['macro_f1']:.3f}): difference {d['diff']:+.3f} macro-F1 (paired bootstrap 95% CI "
            f"{d['lo']:+.3f}..{d['hi']:+.3f}), i.e. {verdict}.")
    add("\n")
    add("[TODO interpretation: relate the ranking to pretraining data/recipe and architecture (cite the ViT/Swin/"
        "EfficientNet papers). These are hypotheses - the experiments here do not isolate those factors.]\n")

    # --- efficiency
    add("## 4. Accuracy vs cost\n")
    tt = tradeoff_table(s)
    for bname, r in tt.iterrows():
        add(f"- {bname} ({r['family']}): dim {int(r['dim'])}, {r['params_m']:.2f} M params, extraction "
            f"{r['extract_s']:.0f} s, best classifier {clf_adapter.DISPLAY.get(r['classifier'], r['classifier'])} "
            f"-> macro-F1 {r['macro_f1']:.3f} ({_pct(r['rel_f1'])} of the best).")
    if tt["params_m"].notna().all():
        small = tt["params_m"].idxmin()
        big = tt["macro_f1"].idxmax()
        if small != big:
            add(f"\nThe smallest backbone ({small}, {tt.loc[small, 'params_m']:.2f} M params) reaches "
                f"{_pct(tt.loc[small, 'rel_f1'])} of the best macro-F1 with "
                f"{_pct(tt.loc[small, 'params_m'] / tt.loc[big, 'params_m'])} of {big}'s parameters.")
    add("\nExtraction time is end-to-end (image decoding included, device recorded in extract_log.csv), "
        "so it mixes I/O and model cost.\n")

    # --- error analysis
    add("## 5. Error analysis of the best model\n")
    key = (best["backbone"], best["classifier"])
    p, cm = res.preds[key], res.cms[key]
    dec = decompose_errors(res.y_test, p)
    if dec["n_err"]:
        add(f"{dec['n_err']} of {dec['n']} test images are misclassified. Fruit identity is right for "
            f"{_pct(dec['fruit_acc'])} of the images and the fresh/rotten state for {_pct(dec['state_acc'])}. "
            f"Among the errors, {dec['err_state_only']} keep the fruit but flip fresh/rotten, {dec['err_fruit_only']} "
            f"get the wrong fruit with the right state, {dec['err_both']} get both wrong.")
        add("\nMost frequent confusions (true -> predicted): " + "; ".join(
            f"{c['true']} -> {c['pred']} ({c['count']}, {_pct(c['rate'])} of that class)"
            for c in top_confusions(cm, 5)) + ".")
    else:
        add("The best model makes no test error.")
    pc = res.per_class[(res.per_class["backbone"] == key[0]) & (res.per_class["classifier"] == key[1])]
    pc = pc.sort_values("f1")
    add("\nLowest per-class F1: " + ", ".join(f"{r['class']} {r['f1']:.2f}" for _, r in pc.head(3).iterrows())
        + "; highest: " + ", ".join(f"{r['class']} {r['f1']:.2f}" for _, r in pc.tail(3).iloc[::-1].iterrows()) + ".\n")
    add("[TODO interpretation: look at the misclassified images (e.g. mildly rotten fruit, background, augmented-looking "
        "samples) before giving a reason.]\n")

    # --- fine-tuning (bonus)
    add("## 6. Frozen features vs fine-tuning (bonus)\n")
    if finetune:
        d = finetune["macro_f1"] - best["macro_f1"]
        add(f"End-to-end fine-tuning of {finetune['backbone']} reaches test macro-F1 {finetune['macro_f1']:.3f} "
            f"(accuracy {finetune['accuracy']:.3f}) vs {best['macro_f1']:.3f} for the best frozen-feature pipeline "
            f"({d:+.3f}). It trains {finetune['params_m']:.1f} M parameters in {finetune['train_s'] / 60:.1f} min on "
            f"{finetune.get('device', '?')}, versus a classifier fit of {best['fit_s']:.1f} s on pre-extracted features.\n")
    else:
        add("[TODO: run the fine-tuning cell (RUN_FINETUNE) and compare with the best frozen pipeline.]\n")

    # --- limitations
    add("## 7. Limitations\n")
    add(f"- One fixed split and one seed; the test set has only {n_test} images, so rankings of close models are uncertain.\n"
        "- The train split contains offline-augmented copies of its own originals (never of val/test originals).\n"
        "- Backbones are frozen ImageNet models; no domain adaptation of the features.\n"
        "- The test split is used once, for the final evaluation; the models were fitted on the train split only.\n")
    return "\n".join(L)
