"""
phase_4/summarize_hyperparams.py
Đọc các file params/{backbone}_{clf}.json và params/tuning_log.csv được sinh ra bởi phase_4/tune.py để tự động xuất bảng tổng hợp Markdown & LaTeX cho báo cáo.
"""
import json
from pathlib import Path
import pandas as pd

BACKBONES = ["vit_b16", "mobilenet_v2", "efficientnet_b0", "resnet50"]
CLASSIFIERS = ["lr", "svm", "rf"]
CLF_NAMES = {"lr": "Logistic Regression", "svm": "SVM (SVC)", "rf": "Random Forest"}

ROOT = Path(__file__).resolve().parent.parent
PARAMS_DIR = ROOT / "params"
OUT_MD = ROOT / "reports" / "hyperparameter_summary_final.md"


def format_params(params: dict) -> str:
    return ", ".join(f"{k}={v}" for k, v in sorted(params.items()))


def main():
    rows = []
    missing = []
    for bb in BACKBONES:
        for clf in CLASSIFIERS:
            cfg_path = PARAMS_DIR / f"{bb}_{clf}.json"
            if not cfg_path.exists():
                missing.append(cfg_path.name)
                rows.append((bb, CLF_NAMES[clf], "PENDING", "-", "-"))
                continue
            rec = json.loads(cfg_path.read_text(encoding="utf-8"))
            p_str = format_params(rec.get("params", {}))
            f1 = f"{rec['val_macro_f1']:.4f}"
            acc = f"{rec['val_acc']:.4f}"
            rows.append((bb, CLF_NAMES[clf], p_str, f1, acc))

    md_lines = [
        "# Bảng Tổng Hợp Best Hyperparameters (Phase 4)",
        "",
        "| Backbone | Classifier | Best Hyperparameters (`params`) | Val Macro-F1 | Val Accuracy |",
        "| :--- | :--- | :--- | :---: | :---: |",
    ]
    for bb, clf_label, p_str, f1, acc in rows:
        md_lines.append(f"| `{bb}` | {clf_label} | `{p_str}` | {f1} | {acc} |")

    log_path = PARAMS_DIR / "tuning_log.csv"
    if log_path.exists():
        df_log = pd.read_csv(log_path)
        md_lines += [
            "",
            f"- Tổng số lượt thử nghiệm đã ghi nhận trong `tuning_log.csv`: **{len(df_log)} / 352**.",
        ]

    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[OK] Đã xuất bảng tổng hợp tại: {OUT_MD}")
    if missing:
        print(f"[CHÚ Ý] Chưa có {len(missing)} file config: {', '.join(missing)}")


if __name__ == "__main__":
    main()
