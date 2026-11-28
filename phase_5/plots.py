"""Phase 5 figures (matplotlib only). Every function saves a PNG and returns the figure."""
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

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import clf_adapter
from analysis import best_per_backbone, pivot, tradeoff_table
from fruit_classes import CLASSES


def _save(fig, path):
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=160, bbox_inches="tight")
    return fig


def plot_confusion(cm, path=None, title="Confusion matrix (test)", normalize=True):
    cm = np.asarray(cm, dtype=float)
    shown = cm / np.maximum(cm.sum(1, keepdims=True), 1) if normalize else cm
    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    im = ax.imshow(shown, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=90, fontsize=7)
    ax.set_yticks(range(len(CLASSES)), CLASSES, fontsize=7)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title, fontsize=10)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            if cm[i, j] > 0:
                ax.text(j, i, f"{int(cm[i, j])}", ha="center", va="center", fontsize=6,
                        color="white" if shown[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, label="row-normalised" if normalize else "count")
    fig.tight_layout()
    return _save(fig, path)


def plot_heatmap(summary, path=None, metric="macro_f1"):
    p = pivot(summary, metric)
    fig, ax = plt.subplots(figsize=(1.6 + 1.3 * p.shape[1], 1.2 + 0.7 * p.shape[0]))
    im = ax.imshow(p.values, cmap="YlGn", vmin=max(0, np.nanmin(p.values) - 0.05), vmax=min(1, np.nanmax(p.values) + 0.01))
    ax.set_xticks(range(p.shape[1]), [clf_adapter.DISPLAY.get(c, c) for c in p.columns])
    ax.set_yticks(range(p.shape[0]), p.index)
    for i in range(p.shape[0]):
        for j in range(p.shape[1]):
            ax.text(j, i, f"{p.values[i, j]:.3f}", ha="center", va="center", fontsize=9)
    ax.set_title(f"Test {metric} - backbone x classifier")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    return _save(fig, path)


def plot_per_class_f1(per_class, summary, path=None):
    """Per-class F1 of the best classifier of every backbone."""
    best = best_per_backbone(summary)
    fig, ax = plt.subplots(figsize=(11, 4.2))
    w = 0.8 / max(len(best), 1)
    for k, r in enumerate(best.itertuples()):
        d = per_class[(per_class["backbone"] == r.backbone) & (per_class["classifier"] == r.classifier)]
        ax.bar(np.arange(len(d)) + k * w, d["f1"], w, label=f"{r.backbone}+{r.classifier}")
    ax.set_xticks(np.arange(len(CLASSES)) + 0.4 - w / 2, CLASSES, rotation=60, ha="right", fontsize=8)
    ax.set_ylabel("F1")
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=8, ncol=2)
    ax.set_title("Per-class F1 (best classifier of each backbone)")
    fig.tight_layout()
    return _save(fig, path)


def plot_tradeoff(summary, path=None):
    """macro-F1 vs backbone parameters (log), bubble = feature dim."""
    t = tradeoff_table(summary)
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    x = t["params_m"].fillna(1.0)
    ax.scatter(x, t["macro_f1"], s=t["dim"] / 6, alpha=0.6)
    for name, r in t.iterrows():
        ax.annotate(name, (x[name], r["macro_f1"]), textcoords="offset points", xytext=(6, 4), fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("backbone parameters (M, log)  -  bubble size = feature dim")
    ax.set_ylabel("test macro-F1 (best classifier)")
    ax.grid(alpha=0.3)
    ax.set_title("Accuracy vs model size")
    fig.tight_layout()
    return _save(fig, path)


def plot_all(res, out_dir="reports/figures"):
    out = Path(out_dir)
    paths = {"heatmap": out / "f1_heatmap.png", "per_class": out / "per_class_f1.png", "tradeoff": out / "tradeoff.png"}
    plot_heatmap(res.summary, paths["heatmap"])
    plot_per_class_f1(res.per_class, res.summary, paths["per_class"])
    plot_tradeoff(res.summary, paths["tradeoff"])
    for r in best_per_backbone(res.summary).itertuples():
        p = out / f"cm_{r.backbone}_{r.classifier}.png"
        plot_confusion(res.cms[(r.backbone, r.classifier)], p, f"{r.backbone} + {r.classifier} (macro-F1 {r.macro_f1:.3f})")
        paths[f"cm_{r.backbone}"] = p
    b = res.best
    paths["cm_best"] = out / "cm_best.png"
    plot_confusion(res.cms[(b["backbone"], b["classifier"])], paths["cm_best"],
                   f"BEST: {b['backbone']} + {b['classifier']} (macro-F1 {b['macro_f1']:.3f})")
    plt.close("all")
    return paths
