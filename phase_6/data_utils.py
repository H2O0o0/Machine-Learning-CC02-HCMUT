"""Download / extract helpers for Colab (public links only, no Drive mount)."""
from __future__ import annotations

import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path


def _pip(*pkgs):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)


def download(url: str, dest) -> Path:
    """Public link -> file. Google-Drive links go through gdown (installed on demand)."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if "drive.google.com" in url or "docs.google.com" in url:
        try:
            import gdown
        except ImportError:
            _pip("gdown")
            import gdown
        out = gdown.download(url, str(dest), quiet=False, fuzzy=True)
        if not out:
            raise RuntimeError(f"gdown could not fetch {url} (is the link public? quota exceeded?)")
    else:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req) as r, open(dest, "wb") as f:
            shutil.copyfileobj(r, f)
    if dest.suffix == ".zip" and not zipfile.is_zipfile(dest):
        raise RuntimeError(f"{dest} is not a zip (the link probably returned an HTML page, not the file)")
    return dest


def extract_zip(zip_path, out_dir) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        for m in z.namelist():
            if "__MACOSX" in m or Path(m).name.startswith("._"):
                continue
            z.extract(m, out)
    return out


def find_dir_with(base, pattern: str):
    """First directory under base that contains a file matching pattern (e.g. 'extract_log.csv', '*_train.npy')."""
    base = Path(base)
    hits = sorted(base.rglob(pattern), key=lambda p: len(p.parts))
    return hits[0].parent if hits else None


def fetch_features(url: str, dest="features", work="/tmp/_features_dl") -> Path:
    """Download features.zip from a public link and return the folder holding the .npy files."""
    dest = Path(dest)
    if find_dir_with(dest, "*_train.npy") is not None:
        return find_dir_with(dest, "*_train.npy")
    z = download(url, Path(work) / "features.zip")
    extract_zip(z, work + "/x")
    src = find_dir_with(work + "/x", "*_train.npy")
    if src is None:
        raise FileNotFoundError("no '<backbone>_train.npy' inside the downloaded archive")
    dest.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.is_file():
            shutil.copy2(f, dest / f.name)
    return dest


def fetch_images(url: str, dest="/content/datasets", work="/tmp/_images_dl") -> Path:
    """Download the image dataset (needed only for re-extraction / fine-tuning). Returns the dir holding
    'Original Image/' and 'Custom_Augmentations/'."""
    dest = Path(dest)
    hit = find_dir_with(dest, "Original Image") if dest.exists() else None
    if hit is not None:
        return hit
    z = download(url, Path(work) / "datasets.zip")
    extract_zip(z, dest)
    for name in ("Original Image",):
        for p in dest.rglob(name):
            if p.is_dir():
                return p.parent
    raise FileNotFoundError("'Original Image/' folder not found in the downloaded archive")


def ensure_repo(repo_url: str, dest="/content/repo", branch=None) -> Path:
    """Clone the public GitHub repo if the notebook is not already running inside it."""
    dest = Path(dest)
    if not (dest / "phase_5").exists():
        cmd = ["git", "clone", "--depth", "1"] + (["-b", branch] if branch else []) + [repo_url, str(dest)]
        subprocess.run(cmd, check=True)
    return dest
