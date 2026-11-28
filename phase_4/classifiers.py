from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

DEFAULT_SEED = 42

CLASSIFIER_ALIASES: Dict[str, str] = {
    "lr": "lr",
    "logreg": "lr",
    "logistic": "lr",
    "logistic_regression": "lr",
    "logisticregression": "lr",
    "svm": "svm",
    "svc": "svm",
    "rf": "rf",
    "random_forest": "rf",
    "randomforest": "rf",
    "randomforestclassifier": "rf",
}

CLASSIFIER_DISPLAY_NAMES: Dict[str, str] = {
    "lr": "Logistic Regression",
    "svm": "SVM (SVC)",
    "rf": "Random Forest",
}

DEFAULT_CLASSIFIER_PARAMS: Dict[str, Dict[str, Any]] = {
    "lr": {
        "C": 1.0,
        "max_iter": 1000,
        "solver": "lbfgs",
        "class_weight": "balanced",
        "random_state": DEFAULT_SEED,
    },
    "svm": {
        "C": 1.0,
        "kernel": "rbf",
        "gamma": "scale",
        "class_weight": "balanced",
        "random_state": DEFAULT_SEED,
    },
    "rf": {
        "n_estimators": 200,
        "max_depth": None,
        "min_samples_leaf": 1,
        "class_weight": "balanced",
        "random_state": DEFAULT_SEED,
        "n_jobs": -1,
    },
}

DEFAULT_PARAM_GRIDS: Dict[str, Dict[str, List[Any]]] = {
    "lr": {
        "C": [0.01, 0.1, 1.0, 10.0, 100.0],
        "class_weight": ["balanced", None],
    },
    "svm": {
        "C": [0.1, 1.0, 10.0, 50.0],
        "kernel": ["rbf", "linear"],
        "gamma": ["scale", "auto"],
        "class_weight": ["balanced", None],
    },
    "rf": {
        "n_estimators": [100, 200, 500],
        "max_depth": [None, 20, 40],
        "min_samples_leaf": [1, 2, 4],
        "class_weight": ["balanced", None],
    },
}


def resolve_classifier_key(name: str) -> str:
    """Canonicalizes a classifier name or alias to 'lr', 'svm', or 'rf'."""
    key = name.strip().lower().replace("-", "_").replace(" ", "_")
    if key not in CLASSIFIER_ALIASES:
        valid = ", ".join(sorted(CLASSIFIER_DISPLAY_NAMES.keys()))
        raise ValueError(f"Unknown classifier '{name}'. Valid options: {valid}")
    return CLASSIFIER_ALIASES[key]


def load_backbone_features(
    backbone_name: str,
    features_dir: Union[str, Path] = "phase_4/features",
) -> Dict[str, Any]:
    """Loads X_train/val/test.npy, y_train/val/test.npy, and classes.json for a backbone."""
    base_dir = Path(features_dir)
    backbone_dir = base_dir / backbone_name
    if not backbone_dir.exists():
        fallback_dir = Path("features") / backbone_name
        if fallback_dir.exists():
            backbone_dir = fallback_dir
        else:
            raise FileNotFoundError(
                f"Feature directory not found for '{backbone_name}' at '{base_dir / backbone_name}'."
            )

    data: Dict[str, Any] = {"backbone": backbone_name, "features_dir": str(backbone_dir)}
    for split in ("train", "val", "test"):
        x_path = backbone_dir / f"X_{split}.npy"
        y_path = backbone_dir / f"y_{split}.npy"
        if not x_path.exists() or not y_path.exists():
            raise FileNotFoundError(f"Missing {x_path.name} or {y_path.name} in {backbone_dir}.")

        X = np.load(x_path)
        y = np.load(y_path)
        if X.ndim != 2:
            raise ValueError(f"Expected 2D array for {x_path}, got shape {X.shape}.")
        if y.ndim != 1 or y.shape[0] != X.shape[0]:
            raise ValueError(f"Label shape mismatch for {y_path}: {y.shape} vs {X.shape[0]}.")
        if not np.isfinite(X).all():
            raise ValueError(f"Non-finite values (NaN/Inf) found in {x_path}.")

        data[f"X_{split}"] = X
        data[f"y_{split}"] = y

    classes_path = backbone_dir / "classes.json"
    if classes_path.exists():
        with open(classes_path, "r", encoding="utf-8") as f:
            class_to_idx = json.load(f)
        data["class_to_idx"] = class_to_idx
        data["class_names"] = [
            name for name, _ in sorted(class_to_idx.items(), key=lambda kv: kv[1])
        ]
    else:
        n_classes = int(np.unique(data["y_train"]).size)
        data["class_names"] = [str(i) for i in range(n_classes)]
        data["class_to_idx"] = {str(i): i for i in range(n_classes)}

    return data


def build_classifier(
    name: str,
    class_weight: Optional[Union[str, Dict[int, float]]] = "balanced",
    use_scaler: Optional[bool] = None,
    random_state: int = DEFAULT_SEED,
    **kwargs: Any,
) -> BaseEstimator:
    """Builds a configured LR, SVM, or Random Forest estimator (with StandardScaler for LR/SVM)."""
    key = resolve_classifier_key(name)
    params = dict(DEFAULT_CLASSIFIER_PARAMS[key])
    params["class_weight"] = class_weight
    params["random_state"] = random_state
    params.update(kwargs)

    if key == "lr":
        estimator: BaseEstimator = LogisticRegression(**params)
    elif key == "svm":
        estimator = SVC(**params)
    else:
        estimator = RandomForestClassifier(**params)

    should_scale = (key in {"lr", "svm"}) if use_scaler is None else use_scaler
    if should_scale:
        return Pipeline([("scaler", StandardScaler()), ("clf", estimator)])
    return estimator


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Computes Macro-F1 (primary), accuracy, balanced accuracy, per-class report, and confusion matrix."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    labels = list(range(len(class_names))) if class_names is not None else None
    target_names = list(class_names) if class_names is not None else None

    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "classification_report": report,
        "confusion_matrix": cm,
    }


def train_and_evaluate(
    classifier_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_eval: np.ndarray,
    y_eval: np.ndarray,
    class_names: Optional[Sequence[str]] = None,
    class_weight: Optional[Union[str, Dict[int, float]]] = "balanced",
    use_scaler: Optional[bool] = None,
    random_state: int = DEFAULT_SEED,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Fits the classifier on (X_train, y_train) and evaluates on (X_eval, y_eval)."""
    key = resolve_classifier_key(classifier_name)
    model = build_classifier(
        key,
        class_weight=class_weight,
        use_scaler=use_scaler,
        random_state=random_state,
        **kwargs,
    )

    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    train_time_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    y_pred = model.predict(X_eval)
    infer_time_sec = time.perf_counter() - t1

    metrics = evaluate_predictions(y_eval, y_pred, class_names=class_names)
    return {
        "classifier": key,
        "display_name": CLASSIFIER_DISPLAY_NAMES[key],
        "model": model,
        "y_pred": y_pred,
        "train_time_sec": float(train_time_sec),
        "infer_time_sec": float(infer_time_sec),
        **metrics,
    }


def _parse_class_weight(value: str) -> Optional[str]:
    cleaned = value.strip().lower()
    if cleaned in {"none", "null", ""}:
        return None
    if cleaned == "balanced":
        return "balanced"
    raise ValueError(f"Unsupported --class-weight '{value}'. Use 'balanced' or 'none'.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Smoke-test shared LR / SVM / RF classifiers on extracted .npy features."
    )
    parser.add_argument("--features-dir", default="phase_4/features", help="Path to extracted features folder.")
    parser.add_argument(
        "--backbones",
        nargs="+",
        default=["vit_b16", "mobilenet_v2", "efficientnet_b0", "resnet50"],
        help="Backbone subdirectories to evaluate.",
    )
    parser.add_argument(
        "--classifiers",
        nargs="+",
        default=["lr", "svm", "rf"],
        help="Classifiers to run (lr, svm, rf).",
    )
    parser.add_argument(
        "--split",
        choices=["val", "test"],
        default="val",
        help="Evaluation split (default: val).",
    )
    parser.add_argument(
        "--class-weight",
        default="balanced",
        help="Class weight strategy: 'balanced' or 'none'.",
    )
    args = parser.parse_args()

    class_weight = _parse_class_weight(args.class_weight)
    rows: List[Dict[str, Any]] = []

    for backbone in args.backbones:
        bundle = load_backbone_features(backbone, features_dir=args.features_dir)
        X_train, y_train = bundle["X_train"], bundle["y_train"]
        X_eval, y_eval = bundle[f"X_{args.split}"], bundle[f"y_{args.split}"]
        class_names = bundle["class_names"]

        for clf_name in args.classifiers:
            res = train_and_evaluate(
                clf_name,
                X_train,
                y_train,
                X_eval,
                y_eval,
                class_names=class_names,
                class_weight=class_weight,
            )
            cm = res["confusion_matrix"]
            assert cm.shape == (len(class_names), len(class_names)), f"Unexpected CM shape {cm.shape}"
            rows.append(
                {
                    "backbone": backbone,
                    "classifier": res["display_name"],
                    "split": args.split,
                    "class_weight": str(class_weight),
                    "macro_f1": round(res["macro_f1"], 4),
                    "accuracy": round(res["accuracy"], 4),
                    "balanced_acc": round(res["balanced_accuracy"], 4),
                    "train_s": round(res["train_time_sec"], 2),
                }
            )

    df_res = pd.DataFrame(rows)
    print(df_res.to_string(index=False))


if __name__ == "__main__":
    main()
