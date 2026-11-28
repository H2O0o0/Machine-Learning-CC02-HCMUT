"""Build the submission zip with the layout the assignment asks for (notebooks/ modules/ reports/ features/).

The repo keeps its code in phase_N/ folders (the notebook imports from them). The zip therefore contains BOTH:
  * the phase_N/ folders as they are, so notebooks/main_colab.ipynb still runs unchanged inside the zip, and
  * modules/  = flat copy of every non-test .py of phase_2..phase_6 (the folder the spec lists).

    python phase_6/make_submission.py --out submission.zip                 # features/ included (.npy, json, csv)
    python phase_6/make_submission.py --out submission.zip --no-features   # features only via the public link
Prints what is still missing (mandatory folders, PDF report, README / notebook TODO links, name clashes in modules/).
"""
from __future__ import annotations

import argparse
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANDATORY = ("notebooks", "modules", "reports", "features")
PHASES = tuple(f"phase_{i}" for i in range(1, 7))
MIRROR = PHASES[1:]                                  # phase_1 is EDA scripts, not library code
EXTRA_DIRS = ("params", "specs") + PHASES
EXTRA_FILES = ("README.md", "requirements.txt", "split.csv", ".gitignore")
SKIP_SUFFIX = {".aux", ".log", ".out", ".toc", ".pyc", ".synctex.gz", ".fls", ".fdb_latexmk"}
SKIP_PARTS = {"__pycache__", ".ipynb_checkpoints", ".git", "datasets", "data", ".pytest_cache"}


def _files(base: Path):
    for p in sorted(base.rglob("*")):
        if p.is_file() and not (SKIP_PARTS & set(p.relative_to(ROOT).parts)) and p.suffix not in SKIP_SUFFIX:
            yield p


def _mirror_modules():
    """-> ([(source path, 'modules/<name>.py')], [clash messages])"""
    seen, out, clashes = {}, [], []
    for ph in MIRROR:
        for p in sorted((ROOT / ph).glob("*.py")) if (ROOT / ph).is_dir() else []:
            if p.name.startswith("test_") or p.name == "__init__.py":
                continue
            if p.name in seen:
                clashes.append(f"modules/{p.name}: {seen[p.name]} and {ph} both have it (kept the first)")
                continue
            seen[p.name] = ph
            out.append((p, f"modules/{p.name}"))
    return out, clashes


def build(out: Path, include_features=True) -> list:
    problems, n = [], 0
    mirror, clashes = _mirror_modules()
    problems += clashes
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for d in MANDATORY + EXTRA_DIRS:
            if d == "features" and not include_features:
                continue
            base = ROOT / d
            if not base.is_dir():
                if d in MANDATORY and d != "modules":
                    problems.append(f"missing folder {d}/")
                continue
            for p in _files(base):
                z.write(p, p.relative_to(ROOT).as_posix())
                n += 1
        if "modules/__init__.py" not in z.namelist():      # the repo already ships one -> do not write it twice
            z.writestr("modules/__init__.py", "")
        for src, arc in mirror:
            z.write(src, arc)
            n += 1
        for f in EXTRA_FILES:
            if (ROOT / f).is_file():
                z.write(ROOT / f, f)
                n += 1
    if not mirror:
        problems.append("modules/ would be empty (no phase_2..6 code found)")
    if not list((ROOT / "reports").glob("*.pdf")):
        problems.append("reports/ has no PDF report yet")
    if include_features and not list((ROOT / "features").glob("*_train.npy")):
        problems.append("features/ has no <backbone>_train.npy")
    readme = ROOT / "README.md"
    if readme.exists() and re.search(r"TODO", readme.read_text(encoding="utf-8")):
        problems.append("README.md still contains TODO")
    for nb in (ROOT / "notebooks").glob("*.ipynb"):
        if re.search(r'"(REPO_URL|FEATURES_URL|DATA_URL)\s*=\s*\\"[^"]*TODO', nb.read_text(encoding="utf-8")):
            problems.append(f"{nb.name}: a public link is still TODO")
    if not list((ROOT / "phase_4").glob("classifiers.py")) and not (ROOT / "modules" / "classifiers.py").exists():
        problems.append("no phase_4/classifiers.py: the notebook would use the fallback classifiers")
    print(f"{out}  ({out.stat().st_size / 1e6:.1f} MB, {n} files)")
    return problems


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="submission.zip")
    ap.add_argument("--no-features", action="store_true")
    a = ap.parse_args()
    probs = build(Path(a.out), not a.no_features)
    for p in probs:
        print("CHECK:", p)
    print("=> ready" if not probs else f"=> {len(probs)} thing(s) to fix before submitting")
