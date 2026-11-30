# Fresh / Rotten Fruit Classification, Deep Feature Extraction (CNN & Vision Transformer)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/H2O0o0/Machine-Learning-CC02-HCMUT/blob/main/notebooks/main_colab.ipynb)

---

## 1. Course & Instructor Information

| Field | Details                             |
|---|-------------------------------------|
| **Course Name** | Machine Learning (CO3117)           |
| **Semester & Academic Year** | Semester I, Academic Year 2026–2027 |
| **Instructor** | Trương Vĩnh Lân                     |

---

## 2. Group Members

| No. | Full Name | Student ID | Email |
|---|---|------------|---|
| 1 | Triệu Thiên Ân | `2452113`  | `an.trieucompsci@hcmut.edu.vn` | 
| 2 | Vũ Quang Trung | `2453343`  | `trung.vu06@hcmut.edu.vn` | 
| 3 | Phạm Gia Hưng | `2452430`  | `hung.pham2452430uwu@hcmut.edu.vn` | 
| 4 | Phạm Gia Hưng | `2452431`  | `hung.phamgia06@hcmut.edu.vn` | 

---

## 3. Assignment Objectives

This project implements a complete, reproducible **traditional Machine Learning pipeline with modern deep-learning feature extraction** for **16-class Fresh / Rotten Fruit Image Classification** (8 fruit types × Fresh/Rotten = 16 classes; `5,414` leak-free images split into `4,444` train / `466` val / `504` test):

1. **Exploratory Data Analysis (EDA):** Inspect image resolutions, color channels, corrupt files, class distribution/imbalance, pixel statistics, and augmentation patterns.
2. **Leakage-Free Preprocessing & Split:** Deduplicate via MD5 + pHash, map augmented images back to their source images, and produce a frozen grouped split (`split.csv`) so all models share the exact same `train` / `val` / `test` sets.
3. **Frozen Deep Feature Extraction:** Extract fixed-length embeddings (`.npy`) using pretrained CNNs (`MobileNetV2`, `EfficientNet-B0`, `ResNet50`) and a Vision Transformer (`ViT-B/16` pretrained on ImageNet-21k) with backbone-specific preprocessing (`weights.transforms()` / `timm.data.create_transform`).
4. **Downstream Traditional Classifiers & Hyperparameter Tuning:** Train and tune **Logistic Regression**, **SVM (SVC)**, and **Random Forest** on the saved `.npy` features using validation Macro-F1.
5. **Comprehensive Evaluation & Comparison:** Evaluate once on the held-out `test` set using **Macro-F1** (primary metric), accuracy, balanced accuracy, per-class precision/recall/F1, and 16×16 confusion matrices, alongside parameter count and extraction/training cost.
6. **Deep Learning Extension (Bonus):** Compare the frozen-feature traditional pipeline against end-to-end fine-tuning of the best backbone (`phase_5/fine_tune.py`).

---

## 4. Links to Deliverables & Public Data

| Deliverable / Resource | Link |
|---|---|
| **GitHub Repository** | https://github.com/H2O0o0/Machine-Learning-CC02-HCMUT |
| **Main Colab Notebook (`Run all`)** | https://colab.research.google.com/github/H2O0o0/Machine-Learning-CC02-HCMUT/blob/main/notebooks/main_colab.ipynb) |
| **PDF Assignment Report** | [reports/Main.pdf](reports/Main.pdf) *(LaTeX source: [reports/Main.tex](reports/Main.tex))* |
| **Pre-extracted Features (`.npy` Public Release)** | https://github.com/H2O0o0/Machine-Learning-CC02-HCMUT/releases/download/v1.0-features/features_normalized.zip |
| **Raw Dataset (Mendeley Data)** | https://data.mendeley.com/datasets/bdd69gyhv8/1 *(Direct archive used in Colab: `https://data.mendeley.com/public-files/datasets/bdd69gyhv8/files/de93ba06-6a58-45e3-913d-837b2ae52acb/file_downloaded`)* |

---

## 5. Project Folder Structure

```text
Machine-Learning-CC02-HCMUT/
├── notebooks/
│   └── main_colab.ipynb                   # Main Colab frontend (Runtime -> Run all, no Drive mount)
├── modules/
│   └── __init__.py                        # Submission mirror target (populated by phase_6/make_submission.py)
├── phase_1/                               # EDA, bad-image check, pixel/outlier stats, split generation
│   ├── phase1.ipynb
│   ├── phase1_colab.ipynb
│   ├── check_size_channel_error_histogram.py
│   ├── Phase1_Class Distribution.py / .ipynb
│   ├── Duplicate+Augment+Split.ipynb
│   ├── make_augmented.py
│   └── outputs/                           # bad_images.txt, eda_size.png, image_info.csv
├── phase_2/                               # Dataset, leak verification, and backbone-specific transforms
│   ├── dataset.py                         # Shared FruitDataset & DataLoader reading split.csv
│   ├── transform.py                       # BACKBONE_REGISTRY & weights.transforms() / timm transforms
│   ├── phase2_transform.ipynb
│   ├── test_dataset.py
│   ├── test_split.py
│   └── distribution_after_split.csv
├── phase_3/                               # Frozen feature extraction & .npy validation
│   ├── extract_features.py                # Shared frozen extractor template (eval, no_grad, head removed)
│   ├── feature_log.py                     # Validates .npy shapes, NaNs, split alignment & summary table
│   ├── fruit_classes.py
│   ├── tables.py
│   ├── phase3-train-val-test.ipynb        # Kaggle GPU feature extraction notebook
│   ├── phase3_load_and_verify_features.ipynb
│   ├── extraction_summary.csv
│   └── test_extract_features.py
├── phase_4/                               # Downstream classifiers & val hyperparameter tuning
│   ├── classifiers.py                     # Shared LR / SVM / RF builder (StandardScaler + class_weight)
│   ├── tune.py                            # Grid search on val split
│   ├── summarize_hyperparams.py
│   ├── hyperparameter_summary_final.md
│   └── test_tune.py
├── phase_5/                               # Test evaluation, plots, analysis & fine-tuning bonus
│   ├── evaluate.py                        # 4x3 test evaluation, bootstrap CI, per-class & CM export
│   ├── clf_adapter.py                     # Connects Phase 4 classifiers.py & params/ to Phase 5
│   ├── analysis.py
│   ├── plots.py
│   └── fine_tune.py                       # End-to-end fine-tuning bonus
├── phase_6/                               # Colab data/feature download utils & submission packager
│   ├── data_utils.py                      # Public link downloader (no Google Drive mount)
│   ├── make_submission.py                 # Builds submission.zip (notebooks/ modules/ reports/ features/)
│   └── Pipeline.png
├── params/                                # Tuned best hyperparameters (*.json) & tuning_log.csv
├── reports/                               # LaTeX report, figures, and exported result tables
│   ├── Main.tex / Main.pdf
│   ├── feature_summary.csv / .md / .tex
│   ├── discussion_draft.md
│   ├── figures/                           # f1_heatmap.png, per_class_f1.png, tradeoff.png, cm_*.png
│   └── results/                           # results_summary.csv / .md, per_class.csv, pred_*.npy
├── specs/
│   ├── MLAssignment_ELv2.md
│   └── MLAssignment_ELv2.pdf
├── split.csv                              # Frozen leak-free split (4,444 train / 466 val / 504 test)
└── requirements.txt                       # Python dependencies
```

---

## 6. Notebook Execution Guidelines

### 6.1 Running on Google Colab (Recommended — No Drive Mount)

1. Open [notebooks/main_colab.ipynb in Google Colab](https://colab.research.google.com/github/H2O0o0/Machine-Learning-CC02-HCMUT/blob/main/notebooks/main_colab.ipynb).
2. *(Optional)* To also run feature re-extraction (`RUN_EXTRACTION = True`) or end-to-end fine-tuning (`RUN_FINETUNE = True`), select **Runtime → Change runtime type → T4 GPU**. With the default `False` settings, CPU runtime finishes in under 2 minutes using the pre-extracted `.npy` features.
3. Click **Runtime → Run all**.
   - The notebook automatically clones this repository, installs any missing packages, and downloads `features_normalized.zip` from the public GitHub Release URL (`FEATURES_URL`) with **no Google Drive mount required**.

### 6.2 Running Locally

**1. Install dependencies** (Python 3.10+ recommended):
```bash
git clone https://github.com/H2O0o0/Machine-Learning-CC02-HCMUT.git
cd Machine-Learning-CC02-HCMUT
python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Key dependencies from [requirements.txt](requirements.txt): `numpy>=1.24.0`, `pandas>=2.0.0`, `scipy>=1.10.0`, `scikit-learn>=1.3.0`, `pillow>=9.5.0`, `imagehash>=4.3.1`, `torch>=2.0.0`, `torchvision>=0.15.0`, `timm>=0.9.0`, `matplotlib>=3.7.0`, `seaborn>=0.12.0`, `tqdm>=4.65.0`, `gdown>=5.0.0`.

**2. Download pre-extracted features** into `features/`:
```bash
mkdir -p features
curl -L -o features_normalized.zip \
  https://github.com/H2O0o0/Machine-Learning-CC02-HCMUT/releases/download/v1.0-features/features_normalized.zip
unzip -q features_normalized.zip -d features/
```

**3. Verify features, tune, evaluate, and package submission:**
```bash
python phase_3/feature_log.py --features features --csv split.csv
python phase_5/evaluate.py --features features --out reports/results
python phase_6/make_submission.py --out submission.zip
```

**4. Compile the PDF report:**
```bash
cd reports
pdflatex -interaction=nonstopmode Main.tex
pdflatex -interaction=nonstopmode Main.tex
```
