"""Adapter between Phase 5/6 and the Phase 4 module (classifiers.py) - written to survive whatever shape it ends up in.

Phase 5 needs ONE thing from Phase 4: for a name in {lr, svm, rf} -> an estimator with .fit(X, y) / .predict(X).

WHERE it looks for the file  (first hit wins):  phase_4/classifiers.py, modules/classifiers.py, classifiers.py (repo root),
then any  classifier*.py  at most 3 levels deep (skips .venv, site-packages, tests).
HOW it recognises the contract  (any ONE of these):
  1. a builder function   build_classifier / get_classifier / make_classifier / create_classifier / build_model /
                          get_model / make_model / create_model  (name, **params)   [also (name, params) or (name)]
  2. a registry dict      CLASSIFIERS / MODELS / CLASSIFIER_REGISTRY / MODEL_REGISTRY / REGISTRY, or a function
                          get_classifiers() / get_models() / ... returning one.  Values may be classes, factories
                          or ready-made estimators (cloned).  Keys: lr|svm|rf or sklearn-ish aliases.
  3. one function per model   build_lr / make_svm / get_rf / create_random_forest / lr_classifier / svm_model ...
The returned object may be a sklearn Pipeline (Phase 5 never scales features itself) or a GridSearchCV.
`random_state` / `seed` is passed only if the callable accepts it and the params do not already set it.

FINAL hyper-parameters  (first source that has the classifier wins):
  params/final_config.json | phase_4/params/final_config.json | phase_4/final_config.json     (+ other *.json next to it)
      {"lr": {...}, "svm": {...}, "rf": {...}}   (same for all backbones)
   or {"resnet50": {"lr": {...}, ...}, "vit_b16": {...}}   (per backbone)
   a value may be wrapped: {"best_params": {...}} / {"params": {...}} / {"hyperparameters": {...}}
  then module-level FINAL_CONFIG / FINAL_PARAMS / BEST_PARAMS / DEFAULT_PARAMS / PARAMS of classifiers.py.
If params are rejected by the constructor, they are applied with set_params (also on the last step of a Pipeline).

If NO classifiers file exists at all a FALLBACK (StandardScaler+LR, SVC-RBF, RandomForest, class_weight='balanced') is
used so everything runs end to end; every result row carries `clf_source`, and fallback numbers must NOT be reported.
If a file EXISTS but cannot be imported / understood, this raises (with the reason) instead of silently falling back.

Debug:  python phase_5/clf_adapter.py        -> prints what was found and trial-builds lr / svm / rf.
"""
from __future__ import annotations

import importlib
import importlib.util
import inspect
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]

CANON = {"lr": "lr", "logreg": "lr", "logistic": "lr", "logistic_regression": "lr", "logisticregression": "lr",
         "svm": "svm", "svc": "svm", "linear_svc": "svm", "linearsvc": "svm", "support_vector_machine": "svm",
         "rf": "rf", "random_forest": "rf", "randomforest": "rf", "randomforestclassifier": "rf"}
DISPLAY = {"lr": "LogReg", "svm": "SVM", "rf": "RandomForest"}
LONG = {"lr": ("lr", "logreg", "logistic_regression", "logistic"), "svm": ("svm", "svc", "support_vector_machine"),
        "rf": ("rf", "random_forest", "randomforest")}

BUILDER_NAMES = ("build_classifier", "get_classifier", "make_classifier", "create_classifier",
                 "build_model", "get_model", "make_model", "create_model")
REGISTRY_NAMES = ("CLASSIFIERS", "MODELS", "CLASSIFIER_REGISTRY", "MODEL_REGISTRY", "REGISTRY", "CLASSIFIER_FACTORIES")
REGISTRY_FUNCS = ("get_classifiers", "get_models", "make_classifiers", "build_classifiers", "all_classifiers")
PARAM_ATTRS = ("FINAL_CONFIG", "FINAL_PARAMS", "BEST_PARAMS", "DEFAULT_PARAMS", "PARAMS")
WRAP_KEYS = ("best_params", "params", "hyperparameters", "hyper_parameters", "config")
SKIP_DIRS = {".venv", "venv", "site-packages", "tests", "__pycache__", ".git", "node_modules"}

_cache: dict = {}


class ClassifierModuleError(RuntimeError):
    """A Phase 4 classifiers file exists but this adapter cannot use it."""


def canon(name: str) -> str:
    k = str(name).lower().replace("-", "_").replace(" ", "_")
    if k not in CANON:
        raise ValueError(f"unknown classifier {name!r}; use one of {sorted(set(CANON.values()))}")
    return CANON[k]


def reset():
    """Forget the cached lookup (call after classifiers.py appears / changes in a running notebook)."""
    _cache.clear()
    for m in [m for m in sys.modules if m.startswith("_phase4_") or m in ("modules.classifiers", "classifiers",
                                                                         "phase_4.classifiers")]:
        sys.modules.pop(m, None)


# ----------------------------------------------------------------------------- locating + importing the module
def find_classifier_files(root=None) -> list:
    root = Path(root or _ROOT)
    first = [root / "phase_4" / "classifiers.py", root / "modules" / "classifiers.py", root / "classifiers.py"]
    found = [p for p in first if p.is_file()]
    for p in sorted(root.rglob("classifier*.py"), key=lambda q: (len(q.parts), str(q))):
        rel = p.relative_to(root).parts
        if len(rel) <= 4 and not (SKIP_DIRS & set(rel)) and not p.name.startswith("test_") and p not in found:
            found.append(p)
    return found


def _import_file(path: Path):
    """Load a file by path (own folder on sys.path so its sibling imports work); fall back to package import."""
    errors = []
    d = str(path.parent)
    added = d not in sys.path
    if added:
        sys.path.insert(0, d)
    try:
        spec = importlib.util.spec_from_file_location(f"_phase4_{path.stem}", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        return mod, errors
    except Exception as e:                       # noqa: BLE001 - reported, then the package route is tried
        errors.append(f"path import: {type(e).__name__}: {e}")
        sys.modules.pop(f"_phase4_{path.stem}", None)
    finally:
        if added and d in sys.path:
            sys.path.remove(d)
    rel = path.relative_to(_ROOT).with_suffix("")
    dotted = ".".join(rel.parts)
    if str(_ROOT) not in sys.path:
        sys.path.insert(0, str(_ROOT))
    try:
        return importlib.import_module(dotted), errors
    except Exception as e:                       # noqa: BLE001
        errors.append(f"package import {dotted}: {type(e).__name__}: {e}")
    return None, errors


def _per_model_candidates(kind: str):
    for alias in LONG[kind]:
        for pre in ("build_", "make_", "get_", "create_", "new_", ""):
            yield f"{pre}{alias}"
        for suf in ("_classifier", "_model", "_clf"):
            yield f"{alias}{suf}"
            for pre in ("build_", "make_", "get_", "create_"):
                yield f"{pre}{alias}{suf}"


def _inspect_module(mod, path):
    """-> dict(kind=..., get=callable(name)->factory) or raises ClassifierModuleError."""
    # 1. one builder taking the name
    for n in BUILDER_NAMES:
        fn = getattr(mod, n, None)
        if callable(fn):
            return {"kind": f"builder:{n}", "factory": lambda name, _fn=fn: _fn_with_name(_fn, name)}
    # 2. registry
    reg = next((getattr(mod, n) for n in REGISTRY_NAMES if isinstance(getattr(mod, n, None), dict)), None)
    reg_name = next((n for n in REGISTRY_NAMES if isinstance(getattr(mod, n, None), dict)), None)
    if reg is None:
        for n in REGISTRY_FUNCS:
            fn = getattr(mod, n, None)
            if callable(fn):
                try:
                    r = fn()
                except TypeError:
                    continue
                if isinstance(r, dict) and r:
                    reg, reg_name = r, f"{n}()"
                    break
    if reg:
        table = {}
        for k, v in reg.items():
            try:
                table[canon(k)] = v
            except ValueError:
                pass
        if table:
            return {"kind": f"registry:{reg_name}", "factory": lambda name, _t=table: _t[name], "has": set(table)}
    # 3. one function (or class) per model
    per = {}
    for kind in ("lr", "svm", "rf"):
        for n in _per_model_candidates(kind):
            if callable(getattr(mod, n, None)) and not n.startswith("_"):
                per[kind] = getattr(mod, n)
                break
    if per:
        return {"kind": "per-model functions", "factory": lambda name, _p=per: _p[name], "has": set(per)}
    public = [n for n in dir(mod) if not n.startswith("_")]
    raise ClassifierModuleError(
        f"{path} was found but exposes none of: a builder {BUILDER_NAMES[:3]}..., a registry dict {REGISTRY_NAMES[:3]}..., "
        f"or per-model functions (build_lr/build_svm/build_rf). Public names in it: {public[:25]}. "
        f"Either adapt the file or extend phase_5/clf_adapter.py::_inspect_module.")


def _fn_with_name(fn, name):
    """Bind the classifier name; __wrapped__ lets inspect.signature see the real parameters (for random_state)."""
    def bound(*args, **kw):
        return fn(name, *args, **kw)
    bound.__wrapped__ = fn
    return bound


def _find_phase4(root=None):
    key = str(root or _ROOT)
    if key in _cache:
        return _cache[key]
    files = find_classifier_files(root)
    if not files:
        _cache[key] = None
        return None
    problems = []
    for path in files:
        mod, errs = _import_file(path)
        if mod is None:
            problems.append(f"{path}: " + " | ".join(errs))
            continue
        try:
            info = _inspect_module(mod, path)
        except ClassifierModuleError as e:
            problems.append(str(e))
            continue
        info.update(module=mod, path=path)
        info["label"] = f"phase4:{path.relative_to(_ROOT) if _ROOT in path.parents else path.name}[{info['kind']}]"
        _cache[key] = info
        return info
    raise ClassifierModuleError("classifier file(s) exist but none is usable:\n  " + "\n  ".join(problems))


# ----------------------------------------------------------------------------- building an estimator
def _fallback(name: str, params: dict, seed: int):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    if name == "lr":
        kw = dict(C=1.0, max_iter=2000, class_weight="balanced", random_state=seed) | params
        return make_pipeline(StandardScaler(), LogisticRegression(**kw))
    if name == "svm":
        kw = dict(kernel="rbf", C=10.0, gamma="scale", class_weight="balanced", random_state=seed) | params
        return make_pipeline(StandardScaler(), SVC(**kw))
    kw = dict(n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=seed) | params
    return RandomForestClassifier(**kw)


def _accepts(fn, kw: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return kw in sig.parameters or any(p.kind is p.VAR_KEYWORD for p in sig.parameters.values())


def apply_params(est, params: dict):
    """set_params, retrying the keys on the last step of a Pipeline (key -> '<step>__key')."""
    if not params:
        return est
    try:
        est.set_params(**params)
        return est
    except (ValueError, AttributeError):
        pass
    steps = getattr(est, "steps", None)
    if steps:
        last = steps[-1][0]
        est.set_params(**{(k if "__" in k else f"{last}__{k}"): v for k, v in params.items()})
        return est
    raise ValueError(f"{type(est).__name__} rejected params {sorted(params)}")


def _make(factory, name: str, params: dict, seed: int):
    """Call a factory that may be a class, a function(**params), a function(name, ...) or a ready estimator."""
    if hasattr(factory, "fit") and hasattr(factory, "predict") and not inspect.isclass(factory):
        from sklearn.base import clone
        return apply_params(clone(factory), params)
    kw, seeded = dict(params), False
    for seed_kw in ("random_state", "seed"):
        if seed_kw not in kw and _accepts(factory, seed_kw):
            kw[seed_kw], seeded = seed, True
            break
    forms = [lambda: factory(**kw)]
    if seeded:
        forms.append(lambda: factory(**params))                 # seed kwarg was not really accepted
    if hasattr(factory, "__wrapped__"):
        forms.append(lambda: factory(dict(params)))             # builder(name, params_dict)
    if not params:
        forms.append(lambda: factory())                         # builder(name) only
    last = None
    for call in forms:
        try:
            return call()
        except TypeError as e:                                  # signature mismatch -> next call form
            last = e
    raise TypeError(f"could not call {factory!r} with params {sorted(kw)}: {last}")


def build(name: str, params: dict | None = None, seed: int = 42, root=None):
    """-> (estimator, source_label). Uses Phase 4 if present, else the fallback."""
    name, params = canon(name), dict(params or {})
    info = _find_phase4(root)
    if info is None:
        return _fallback(name, params, seed), "fallback"
    if info.get("has") is not None and name not in info["has"]:
        raise ClassifierModuleError(f"{info['label']} has no entry for {name!r} (has {sorted(info['has'])})")
    factory = info["factory"](name)
    try:
        est = _make(factory, name, params, seed)
    except TypeError:
        est = _make(factory, name, {}, seed)               # constructor refuses the params ...
        est = apply_params(est, params)                    # ... try set_params
    if inspect.isclass(est):
        est = est()
    if not (hasattr(est, "fit") and hasattr(est, "predict")):
        raise TypeError(f"{info['label']} returned {type(est)} without fit/predict for {name!r}")
    return est, info["label"]


def source_label(root=None) -> str:
    info = _find_phase4(root)
    return info["label"] if info else "fallback"


# ----------------------------------------------------------------------------- final hyper-parameters
def _is_clf_key(k) -> bool:
    return str(k).lower().replace("-", "_").replace(" ", "_") in CANON


def _unwrap(v):
    if isinstance(v, dict):
        for w in WRAP_KEYS:
            if isinstance(v.get(w), dict) and not _is_clf_key(w):
                return dict(v[w])
        return dict(v)
    return {}


def _normalise(raw: dict) -> dict:
    raw = {k: v for k, v in raw.items() if not str(k).startswith("_") and isinstance(v, dict)}
    out: dict = {}
    if raw and all(_is_clf_key(k) for k in raw):
        out["*"] = {canon(k): _unwrap(v) for k, v in raw.items()}
    else:
        for bb, d in raw.items():
            if isinstance(d, dict) and d and all(_is_clf_key(k) for k in d if not str(k).startswith("_")):
                out[bb] = {canon(k): _unwrap(v) for k, v in d.items() if not str(k).startswith("_")}
    return out


def find_params_dir(root=None):
    root = Path(root or _ROOT)
    for cand in (root / "params", root / "phase_4" / "params", root / "phase_4"):
        if cand.is_dir() and (cand / "final_config.json").exists():
            return cand
    for cand in (root / "params", root / "phase_4" / "params"):
        if cand.is_dir() and any(p for p in cand.glob("*.json") if not p.name.endswith(".example.json")):
            return cand
    return root / "params"


def load_final_params(path="auto", root=None) -> dict:
    """-> {backbone_or_'*': {clf: params}}.  path: 'auto' | dir | json file | dict."""
    if isinstance(path, dict):
        raw = path
    else:
        p = find_params_dir(root) if path in (None, "auto") else Path(path)
        raw = {}
        if p.is_file():
            raw = json.loads(p.read_text())
        elif p.is_dir():
            f = p / "final_config.json"
            if f.exists():
                raw = json.loads(f.read_text())
            for g in sorted(p.glob("*.json")):
                if g.name == "final_config.json" or g.name.endswith(".example.json"):
                    continue
                data = json.loads(g.read_text(encoding="utf-8"))
                if isinstance(data, dict) and "backbone" in data and "clf" in data:
                    inner = next((data[k] for k in WRAP_KEYS if isinstance(data.get(k), dict)), {})
                    raw.setdefault(str(data["backbone"]), {}).setdefault(str(data["clf"]), inner)
                else:
                    raw.setdefault(g.stem.replace("_final", ""), data)
    out = _normalise(raw) if isinstance(raw, dict) else {}
    if not out and (path in (None, "auto") or isinstance(path, (str, Path))):       # module-level defaults of classifiers.py
        try:
            info = _find_phase4(root)
        except ClassifierModuleError:
            info = None
        if info:
            for a in PARAM_ATTRS:
                v = getattr(info["module"], a, None)
                if isinstance(v, dict) and _normalise(v):
                    return _normalise(v)
    return out


def params_for(cfg: dict, backbone: str, name: str) -> dict:
    name = canon(name)
    return dict(cfg.get(backbone, {}).get(name) or cfg.get("*", {}).get(name) or {})


# ----------------------------------------------------------------------------- diagnostics
def describe(root=None) -> str:
    lines = []
    try:
        files = find_classifier_files(root)
        lines.append("classifier files: " + (", ".join(str(f) for f in files) or "none"))
        info = _find_phase4(root)
        lines.append(f"source: {info['label'] if info else 'fallback (NOT final)'}")
    except ClassifierModuleError as e:
        lines.append(f"PROBLEM: {e}")
        return "\n".join(lines)
    cfg = load_final_params("auto", root)
    lines.append("final params: " + (json.dumps(cfg, sort_keys=True)[:400] if cfg else "none found -> builder defaults"))
    for n in ("lr", "svm", "rf"):
        try:
            est, src = build(n, params_for(cfg, "*", n), root=root)
            lines.append(f"  {n:4s} OK  {type(est).__name__}")
        except Exception as e:                       # noqa: BLE001
            lines.append(f"  {n:4s} FAIL {type(e).__name__}: {e}")
    return "\n".join(lines)


if __name__ == "__main__":
    print(describe())
