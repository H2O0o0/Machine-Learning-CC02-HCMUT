"""Tests for dataset.py (FruitDataset, load_split_df, sanity_check, transforms, dataloaders).

Synthetic images only, no downloads. From the folder that holds dataset.py (phase_2/):
    python -m pytest test_dataset.py -q
or from the repo root:
    python -m pytest phase_2/test_dataset.py -q
"""
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

try:
    from modules import dataset as D
except ImportError:                      # dataset.py still sits next to this test (phase_2/)
    import dataset as D

COLS = ["filename", "class", "background", "split"]


def _img(path, size=(120, 80), mode="RGB"):
    path.parent.mkdir(parents=True, exist_ok=True)
    shape = (size[1], size[0], 3) if mode == "RGB" else (size[1], size[0])
    Image.fromarray(np.random.randint(0, 255, shape, dtype="uint8")).save(path)


def _row(name, cls, split):
    return pd.DataFrame([(name, cls, "paper", split)], columns=COLS)


@pytest.fixture
def data(tmp_path):
    """FreshApple + RottenApple, 10 originals each (6 train / 2 val / 2 test), one augmented copy per train image."""
    root = tmp_path / "data"
    rows = []
    for cls in ("FreshApple", "RottenApple"):
        for i in range(10):
            name = f"{cls} ({i}).jpg"
            _img(root / D.ORIGINAL_DIR / cls / name, mode="L" if (cls, i) == ("RottenApple", 9) else "RGB")
            split = "train" if i < 6 else "val" if i < 8 else "test"
            rows.append((name, cls, "paper", split))
            if split == "train":
                aname = f"{cls} ({i}){D.AUG_SUFFIX}.jpg"
                _img(root / D.AUGMENTED_DIR / cls / aname)
                rows.append((aname, cls, "paper", "train"))
    csv = tmp_path / "split.csv"
    pd.DataFrame(rows, columns=COLS).assign(filepath="C:/not/used.jpg").to_csv(csv, index=False)
    return {"csv": csv, "root": root, "df": pd.read_csv(csv), "tmp": tmp_path}


def make(d, split, **kw):
    return D.FruitDataset(d["csv"], d["root"], split, **kw)


# ---------- classes and helpers ----------

def test_class_map_is_fixed_and_sorted():
    assert len(D.CLASSES) == 16 and D.CLASSES == sorted(D.CLASSES)
    assert D.CLASS_TO_IDX["FreshApple"] == 0 and D.CLASS_TO_IDX["RottenApple"] == 8


def test_is_augmented():
    assert D.is_augmented(f"FreshApple (3){D.AUG_SUFFIX}.jpg")
    assert not D.is_augmented("FreshApple (3).jpg")


# ---------- FruitDataset ----------

def test_split_sizes(data):
    assert len(make(data, "train")) == 24
    assert len(make(data, "val")) == 4 and len(make(data, "test")) == 4


def test_labels_follow_fixed_class_map(data):
    assert set(make(data, "train").labels) == {0, 8}
    assert make(data, "val").labels == [0, 0, 8, 8]


def test_path_rules(data):
    paths = make(data, "train").paths
    assert all((D.AUGMENTED_DIR in p) == (D.AUG_SUFFIX in Path(p).stem) for p in paths)
    assert sum(D.AUGMENTED_DIR in p for p in paths) == 12


def test_path_column_overrides_rules(data):
    shutil.copy(data["root"] / D.ORIGINAL_DIR / "FreshApple" / "FreshApple (0).jpg", data["root"] / "elsewhere.jpg")
    df = data["df"][COLS].copy()
    df["path"] = ""
    df.loc[0, "path"] = "elsewhere.jpg"               # row 0 = "FreshApple (0).jpg", train
    csv = data["tmp"] / "with_path.csv"
    df.to_csv(csv, index=False)
    ds = D.FruitDataset(csv, data["root"], "train")
    assert Path(ds.paths[0]).name == "elsewhere.jpg"
    assert D.AUGMENTED_DIR in ds.paths[1] and D.ORIGINAL_DIR in ds.paths[2]      # rows without `path` keep the folder rules


def test_getitem_and_return_path(data):
    img, label = make(data, "val")[0]
    assert img.mode == "RGB" and label == 0
    img, label, path = make(data, "val", return_path=True)[0]
    assert Path(path).name == "FreshApple (6).jpg"


def test_grayscale_image_is_converted_to_rgb(data):
    ds = make(data, "test")                            # last test row is the grayscale "RottenApple (9).jpg"
    img, label = ds[len(ds) - 1]
    assert img.mode == "RGB" and label == 8


# ---------- validation ----------

def _bad_csv(data, mutate):
    p = data["tmp"] / "bad.csv"
    mutate(data["df"][COLS].copy()).to_csv(p, index=False)
    return p


@pytest.mark.parametrize("mutate, exc, msg", [
    (lambda df: df.assign(split=df.split.replace("train", "trainn")), ValueError, "Unknown split values"),
    (lambda df: df.drop(columns=["class"]), ValueError, "missing columns"),
    (lambda df: pd.concat([df, _row("FreshKiwi (1).jpg", "FreshKiwi", "train")]), ValueError, "Unknown classes"),
    (lambda df: pd.concat([df, _row("Ghost (1).jpg", "FreshApple", "train")]), FileNotFoundError, "not found"),
    (lambda df: df[df.split != "test"], ValueError, "No rows"),
])
def test_dataset_guards_on_train(data, mutate, exc, msg):
    # the "No rows" case needs the empty split, the others fail for any split
    split = "test" if msg == "No rows" else "train"
    with pytest.raises(exc, match=msg):
        D.FruitDataset(_bad_csv(data, mutate), data["root"], split)


def test_bad_split_argument(data):
    with pytest.raises(ValueError, match="split must be one of"):
        make(data, "valid")


def test_check_files_false_skips_the_disk_check(data):
    csv = _bad_csv(data, lambda df: pd.concat([df, _row("Ghost (1).jpg", "FreshApple", "train")]))
    assert len(D.FruitDataset(csv, data["root"], "train", check_files=False)) == 25


# ---------- sanity_check (leakage report); the batch loading part is switched off here ----------

@pytest.fixture
def sanity(data, monkeypatch):
    monkeypatch.setattr(D, "build_dataloaders", lambda *a, **k: {})

    def run(csv=None):
        return D.sanity_check(csv or data["csv"], data["root"])
    return run


def test_sanity_ok_on_clean_split(sanity):
    assert sanity() is True


def test_sanity_flags_augmented_image_whose_source_is_in_val(data, sanity, capsys):
    _img(data["root"] / D.AUGMENTED_DIR / "FreshApple" / f"FreshApple (7){D.AUG_SUFFIX}.jpg")   # source (7) is a val image
    csv = _bad_csv(data, lambda df: pd.concat([df, _row(f"FreshApple (7){D.AUG_SUFFIX}.jpg", "FreshApple", "train")]))
    assert sanity(csv) is False
    assert "augmented images whose source is in val/test: 1" in capsys.readouterr().out


def test_sanity_flags_augmented_row_outside_train(data, sanity, capsys):
    csv = _bad_csv(data, lambda df: pd.concat([df, _row(f"FreshApple (0){D.AUG_SUFFIX}.jpg", "FreshApple", "val")]))
    assert sanity(csv) is False
    assert "augmented rows outside train: 1" in capsys.readouterr().out


def test_sanity_flags_same_file_in_two_splits(data, sanity, capsys):
    csv = _bad_csv(data, lambda df: pd.concat([df, df.iloc[[0]].assign(split="val")]))
    assert sanity(csv) is False
    assert "files in >1 split: 1" in capsys.readouterr().out


def test_sanity_flags_missing_file(data, sanity, capsys):
    csv = _bad_csv(data, lambda df: pd.concat([df, _row("Ghost (1).jpg", "FreshApple", "train")]))
    assert sanity(csv) is False
    assert "missing files: 1" in capsys.readouterr().out


# ---------- real torch / torchvision (need the real libraries) ----------

def test_real_torch_eval_transform_shape_and_determinism():
    im = Image.new("RGB", (400, 300), (200, 30, 30))
    a, b = D.build_transforms("val", 224)(im), D.build_transforms("val", 224)(im)
    assert tuple(a.shape) == (3, 224, 224) and bool((a == b).all())
    assert tuple(D.build_transforms("train", 224)(im).shape) == (3, 224, 224)


def test_real_torch_dataloaders(data):
    kw = dict(batch_size=4, num_workers=0, augment=False)           # augment=False -> train is deterministic, not shuffled
    x, y = next(iter(D.build_dataloaders(data["csv"], data["root"], **kw)["train"]))
    x2, y2 = next(iter(D.build_dataloaders(data["csv"], data["root"], **kw)["train"]))
    assert tuple(x.shape) == (4, 3, 224, 224) and y.tolist() == [0, 0, 0, 0]
    assert bool((x == x2).all()) and y.tolist() == y2.tolist()