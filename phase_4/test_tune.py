"""Tests for phase_4/tune.py on synthetic features (uses the group's classifiers.py). No torch, no images.
Run from the repo root:  python -m pytest phase_4/test_tune.py -q
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import classifiers as C   # noqa: E402
import tune as TU         # noqa: E402

NAMES = [f"c{i}" for i in range(4)]


def _make(tmp_path, bb="bb", dim=8, n=(80, 24, 24), seed=0, sep=4):
    """Flat layout exactly as phase_3/extract_features.py writes it; 4 separable classes."""
    rng = np.random.default_rng(seed)
    f = tmp_path / "features"; f.mkdir(exist_ok=True)
    for split, k in zip(("train", "val", "test"), n):
        y = np.arange(k) % 4
        X = rng.normal(size=(k, dim)).astype("float32") + sep * np.eye(4, dim)[y]
        np.save(f / f"{bb}_{split}.npy", X); np.save(f / f"labels_{split}.npy", y.astype("int64"))
    (f / "class_to_idx.json").write_text(json.dumps({c: i for i, c in enumerate(NAMES)}))
    return f


@pytest.fixture
def small_grids(monkeypatch):
    g = C.DEFAULT_PARAM_GRIDS
    monkeypatch.setitem(g, "lr", {"C": [0.1, 1.0], "class_weight": ["balanced", None]})
    monkeypatch.setitem(g, "svm", {"C": [1.0], "kernel": ["rbf", "linear"], "gamma": ["scale", "auto"], "class_weight": ["balanced"]})
    monkeypatch.setitem(g, "rf", {"n_estimators": [20], "max_depth": [None], "min_samples_leaf": [1], "class_weight": ["balanced"]})


def test_ensure_layout_converts_and_loads_with_group_loader(tmp_path):
    f = _make(tmp_path)
    d = TU.ensure_layout(f, "bb")
    assert d == f / "bb" and sorted(p.name for p in d.iterdir()) == sorted(
        [f"X_{s}.npy" for s in ("train", "val", "test")] + [f"y_{s}.npy" for s in ("train", "val", "test")] + ["classes.json"])
    b = C.load_backbone_features("bb", features_dir=f)
    assert b["X_train"].shape == (80, 8) and b["y_val"].shape == (24,) and b["class_names"] == NAMES


def test_ensure_layout_recopies_only_when_source_is_newer(tmp_path):
    f = _make(tmp_path)
    TU.ensure_layout(f, "bb")
    dst = f / "bb" / "X_train.npy"
    t0 = dst.stat().st_mtime_ns
    TU.ensure_layout(f, "bb")
    assert dst.stat().st_mtime_ns == t0                                   # untouched
    np.save(f / "bb_train.npy", np.zeros((80, 8), dtype="float32"))        # re-extracted features
    import os; os.utime(f / "bb_train.npy", (t0 / 1e9 + 5, t0 / 1e9 + 5))
    TU.ensure_layout(f, "bb")
    assert not np.load(dst).any()


def test_missing_features_point_to_extract(tmp_path):
    (tmp_path / "features").mkdir()
    with pytest.raises(FileNotFoundError, match="extract_features"):
        TU.ensure_layout(tmp_path / "features", "nope")


def test_grid_points_collapse_gamma_for_linear_svm():
    pts = TU.grid_points({"C": [1.0], "kernel": ["rbf", "linear"], "gamma": ["scale", "auto"]})
    assert len(pts) == 3                                                   # rbf x2 gamma + linear x1
    assert sum(p["kernel"] == "linear" for p in pts) == 1


def test_tune_writes_config_and_log(tmp_path, small_grids):
    f = _make(tmp_path)
    TU.main("bb", features_dir=f, params_dir=tmp_path / "params")
    for clf in ("lr", "svm", "rf"):
        rec = json.loads((tmp_path / "params" / f"bb_{clf}.json").read_text())
        assert rec["backbone"] == "bb" and rec["clf"] == clf and rec["val_macro_f1"] > 0.9 and "class_weight" in rec["params"]
    log = pd.read_csv(tmp_path / "params" / "tuning_log.csv")
    assert len(log) == 4 + 3 + 1 and set(log["clf"]) == {"lr", "svm", "rf"}
    cws = {str(json.loads(p)["class_weight"]) for p in log[log["clf"] == "lr"]["params"]}
    assert cws == {"balanced", "None"}                                    # class_weight is part of the search


def test_best_record_is_the_argmax_of_the_log(tmp_path, monkeypatch):
    f = _make(tmp_path, sep=3)
    monkeypatch.setitem(C.DEFAULT_PARAM_GRIDS, "rf", {"n_estimators": [1, 50], "max_depth": [1, None], "min_samples_leaf": [1], "class_weight": ["balanced"]})
    TU.main("bb", ["rf"], f, tmp_path / "p")
    rec = json.loads((tmp_path / "p" / "bb_rf.json").read_text())
    log = pd.read_csv(tmp_path / "p" / "tuning_log.csv")
    assert len(log) == 4 and log["val_macro_f1"].min() < 0.5 < 0.9 < log["val_macro_f1"].max()    # grid is not flat
    best = log.loc[log["val_macro_f1"].idxmax()]
    assert rec["params"] == json.loads(best["params"]) and rec["val_macro_f1"] == round(best["val_macro_f1"], 4)


def test_test_split_does_not_influence_the_result(tmp_path, small_grids):
    outs = []
    for seed in (1, 2):
        (tmp_path / str(seed)).mkdir()
        f = _make(tmp_path / str(seed), seed=0)
        y = np.load(f / "labels_test.npy"); np.save(f / "labels_test.npy", np.random.default_rng(seed).permutation(y))
        np.save(f / "bb_test.npy", np.random.default_rng(seed).normal(size=(24, 8)).astype("float32"))
        TU.main("bb", ["lr"], f, tmp_path / f"p{seed}")
        outs.append((tmp_path / f"p{seed}" / "bb_lr.json").read_text())
    assert outs[0] == outs[1]


def test_rerun_replaces_old_rows(tmp_path, small_grids):
    f = _make(tmp_path)
    for _ in range(2):
        TU.main("bb", ["lr"], f, tmp_path / "p")
    TU.main("bb", ["rf"], f, tmp_path / "p")
    log = pd.read_csv(tmp_path / "p" / "tuning_log.csv")
    assert (log["clf"] == "lr").sum() == 4 and (log["clf"] == "rf").sum() == 1


def test_quick_uses_the_small_grid_and_aliases_work(tmp_path, monkeypatch):
    f = _make(tmp_path)
    monkeypatch.setitem(TU.QUICK_GRIDS, "lr", {"C": [1.0], "class_weight": ["balanced"]})
    TU.main("bb", ["logreg"], f, tmp_path / "p", quick=True)
    assert len(pd.read_csv(tmp_path / "p" / "tuning_log.csv")) == 1
    assert (tmp_path / "p" / "bb_lr.json").exists()