"""Tests for extract_features.py (uses dataset.py). Synthetic images + a tiny random model, no downloads.

From the folder that holds dataset.py and extract_features.py (phase_2/):
    python -m pytest test_extract_features.py -q
    REAL_BACKBONES=1 python -m pytest test_extract_features.py -q -k real    # also loads the real pretrained models
"""
import json
import os

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from torch import nn
from torchvision import transforms as T

import sys
from pathlib import Path as _P
_PH2 = str(_P(__file__).resolve().parent.parent / "phase_2")   # dataset.py lives in ../phase_2
if _PH2 not in sys.path:
    sys.path.insert(0, _PH2)
import dataset as D
import extract_features as E

COLS = ["filename", "class", "background", "split"]


def _img(path, size=(120, 80)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.random.randint(0, 255, (size[1], size[0], 3), dtype="uint8")).save(path)


@pytest.fixture
def data(tmp_path):
    """FreshApple + RottenApple, 10 originals each (6 train / 2 val / 2 test), one augmented copy per train image."""
    root = tmp_path / "data"
    rows = []
    for cls in ("FreshApple", "RottenApple"):
        for i in range(10):
            name = f"{cls} ({i}).jpg"
            _img(root / D.ORIGINAL_DIR / cls / name)
            split = "train" if i < 6 else "val" if i < 8 else "test"
            rows.append((name, cls, "paper", split))
            if split == "train":
                aname = f"{cls} ({i}){D.AUG_SUFFIX}.jpg"
                _img(root / D.AUGMENTED_DIR / cls / aname)
                rows.append((aname, cls, "paper", "train"))
    csv = tmp_path / "split.csv"
    pd.DataFrame(rows, columns=COLS).to_csv(csv, index=False)
    return {"csv": csv, "root": root}


@pytest.fixture
def tiny(monkeypatch):
    torch.manual_seed(0)
    model = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 16))
    tf = T.Compose([T.Resize((16, 16)), T.ToTensor()])
    for name in ("tiny_a", "tiny_b"):
        monkeypatch.setitem(E.BACKBONES, name, (lambda: (model, tf), 16))
    return model


def _run(data, name, out, **kw):
    E.run(name, data["csv"], data["root"], out, batch_size=5, num_workers=0, device="cpu", **kw)


def test_run_writes_aligned_files(data, tiny, tmp_path):
    out = tmp_path / "features"
    _run(data, "tiny_a", out)
    f = np.load(out / "tiny_a_train.npy")
    assert f.shape == (24, 16) and f.dtype == np.float32
    assert np.load(out / "labels_train.npy").shape == (24,)
    assert set(np.load(out / "labels_train.npy")) == {0, 8}                     # FreshApple, RottenApple in CLASSES
    names = np.load(out / "filenames_train.npy")
    assert names.shape == (24,) and names.dtype.kind == "U" and names[0] == "FreshApple (0).jpg"
    assert np.load(out / "tiny_a_val.npy").shape == (4, 16) and np.load(out / "tiny_a_test.npy").shape == (4, 16)
    assert json.loads((out / "class_to_idx.json").read_text()) == D.CLASS_TO_IDX
    assert len(pd.read_csv(out / "extract_log.csv")) == 3


def test_no_aug_drops_augmented_rows_from_train_only(data, tiny, tmp_path):
    out = tmp_path / "features"
    _run(data, "tiny_a", out, include_aug=False)
    names = np.load(out / "filenames_train.npy")
    assert len(names) == 12 and not any(D.AUG_SUFFIX in n for n in names)
    assert np.load(out / "tiny_a_val.npy").shape == (4, 16)


def test_features_follow_filename_order(data, tiny, tmp_path):
    out = tmp_path / "features"
    _run(data, "tiny_a", out)
    names = np.load(out / "filenames_train.npy")
    one = D.FruitDataset(data["csv"], data["root"], "train", transform=T.Compose([T.Resize((16, 16)), T.ToTensor()]))[5]
    with torch.no_grad():
        expected = tiny(one[0].unsqueeze(0)).numpy()[0]
    i = list(names).index(os.path.basename(D.FruitDataset(data["csv"], data["root"], "train").paths[5]))
    assert np.allclose(np.load(out / "tiny_a_train.npy")[i], expected, atol=1e-5)


def test_extraction_is_deterministic_and_does_not_train(data, tiny, tmp_path):
    out = tmp_path / "features"
    before = {k: v.clone() for k, v in tiny.state_dict().items()}
    _run(data, "tiny_a", out)
    _run(data, "tiny_b", out)
    assert np.allclose(np.load(out / "tiny_a_train.npy"), np.load(out / "tiny_b_train.npy"))
    assert all(torch.equal(before[k], v) for k, v in tiny.state_dict().items())


def test_misaligned_run_is_refused(data, tiny, tmp_path):
    out = tmp_path / "features"
    _run(data, "tiny_a", out)
    with pytest.raises(ValueError, match="differs from the one on disk"):
        _run(data, "tiny_b", out, include_aug=False)       # different train rows than the first run


def test_wrong_feature_dim_is_refused(data, tiny, tmp_path, monkeypatch):
    monkeypatch.setitem(E.BACKBONES, "tiny_bad", (E.BACKBONES["tiny_a"][0], 999))
    with pytest.raises(ValueError, match="expected 999-d"):
        _run(data, "tiny_bad", tmp_path / "f")


def test_unknown_backbone_is_refused(data, tmp_path):
    with pytest.raises(ValueError, match="unknown backbone"):
        _run(data, "nope", tmp_path / "f")


@pytest.mark.skipif(not os.environ.get("REAL_BACKBONES"), reason="set REAL_BACKBONES=1 to load the real models")
@pytest.mark.parametrize("name", ["mobilenet_v2", "efficientnet_b0", "resnet50", "vit_b16_tv", "vit_b16"])
def test_real_backbone_output_dim(name):
    build, dim = E.BACKBONES[name]
    model, tf = build()
    img = Image.fromarray(np.random.randint(0, 255, (300, 400, 3), dtype="uint8"))
    with torch.no_grad():
        out = model.eval()(tf(img).unsqueeze(0))
    assert tuple(out.shape) == (1, dim)