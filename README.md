# Transformer-Based Feature Extraction for Fresh / Rotten Fruit Classification

**Course Assignment: Machine Learning — Task 3 (Image Data)**
Semester I, Academic Year 2026-2027
Faculty of Computer Science and Engineering — Ho Chi Minh City University of Technology (VNU-HCM)

> **Status:** in progress. Sections marked `<!-- TODO -->` are pending and will be updated by the team.

---

## 1. Scope of this README

This README documents the **Transformer branch of the Task 3 pipeline** first, because it is the part the assignment explicitly requires ("Transformer-based: Vision Transformer (ViT), Swin Transformer") and the part that must be specified precisely.

Scope of the task: **image classification** — each image carries exactly **one label** (fresh / rotten). It is **not** object detection.

---

## 2. What the provided documents actually say about Transformers

This section is a verified audit of the source documents supplied for this project. Every row was read from the original source.

| # | Document | Task / domain | Model used | Uses a Transformer? | Verbatim evidence |
|---|---|---|---|---|---|
| 1 | [arXiv:1910.13232](https://arxiv.org/abs/1910.13232) — *Accident Analysis and Prevention* 134 (2020) 105319 | **Detection** — motorcycle helmet use, 91,000 annotated frames, 7 cities in Myanmar | **RetinaNet** with **ResNet50** backbone | **No** | "In this paper, we used RetinaNet [18] for our helmet use detection task. ... In our experiments, we used ResNet50 [15] as the backbone net." Also: "The provided text does not contain mentions of Transformer, ViT, or BERT architectures." |
| 2 | [arXiv:2312.07482](https://arxiv.org/abs/2312.07482) — *Applied Sciences*, 2021, vol. 11, no. 9, p. 4117 | **Text classification** — grocery catalogue into a 3-level food taxonomy (Midiadia, Spain) | Score-based ranking vs. traditional ML vs. deep neural networks (4 classifiers) | **No Transformer named** | "Our proposal studies three different approaches: a score-based ranking method, traditional machine learning algorithms, and deep neural networks. ... concluding that traditional machine learning algorithms perform better, but closely followed by the score-based approach." |
| 3 | [ScienceDirect S2046043026000614](https://www.sciencedirect.com/science/article/pii/S2046043026000614) — *Real-time pothole detection using yolo models* | **Detection** — potholes from vehicle-mounted cameras | **YOLOv10n, YOLO11n, YOLO11s** | **No ViT / Swin** — attention modules only | "ViT and Swin are not mentioned." Attention appears only as internal YOLO components: "Hybrid of transformer blocks and efficient layer aggregation network (ELAN) variant" (YOLOv7); "cross-stage partial with spatial attention (C2PSA) modules" (YOLO11); "partial self-attention (PSA) modules" (YOLOv10). |
| 4 | [Fresh and Rotten Fruits Classification Using CNN and Transfer Learning](https://www.academia.edu/93381812/Fresh_and_Rotten_Fruits_Classification_Using_CNN_and_Transfer_Learning) | **Classification** — fresh vs. rotten, 3 fruits (apple, banana, orange) | CNN feature extractor + Softmax | **No** | "A Convolutional Neural Network (CNN) is used for extracting the features from input fruit images, and Softmax is used to classify the images into fresh and rotten fruits." |
| 5 | Course assignment, Task 3 | Classification (image) | Suggestions only | **Yes — required** | "Transformer-based: Vision Transformer (ViT), Swin Transformer." |
| 6 | [Mendeley Data — bdd69gyhv8](https://data.mendeley.com/datasets/bdd69gyhv8/1), DOI `10.17632/bdd69gyhv8.1` | Dataset | — | — | "16 types of fruit classes ... 3,200 original images and 12,335 augmented images" |

**Conclusion of the audit:** **none of the four papers uses a Transformer for its core method.** The Transformer requirement comes from the **assignment**, not from the papers. Therefore:

- The Transformer backbone used here must be specified from the **ViT paper** (Section 4), not from the four supplied papers.
- Two of the four papers (#1, #3) are **detection** papers. They are relevant only as **counter-evidence for metric choice** (Section 5) — they report mAP because they predict bounding boxes.
- Paper #4 is the only one on-topic for the classification task and is the reference for the CNN baseline.

---

## 3. Why the pipeline is a classifier, not a detector

The assignment's Task 3 defines the pipeline as *"Modern Feature Extraction (deep learning features): using pretrained deep learning models to extract image features"* + *"These extracted features must be saved as `.npy` or `.h5` files to be used in downstream classification model training"*.

Applied to the supplied documents:

- **RetinaNet (paper #1)** is an object detector: it produces **bounding boxes** and is trained with a box-regression loss plus focal loss; the paper reports *"we stopped training and selected the optimal model after 9 epochs"* on a detection objective and evaluates with **weighted mAP**.
- **YOLO (paper #3)** is likewise a detector: its training configuration includes a **confidence threshold 0.25** and an **"IoU threshold for NMS 0.45"**, with a **"CIoU + BCE"** loss — none of these exist in single-label classification.
- The dataset is organised by class folder with **one label per image** → there are no boxes to regress and no IoU to compute.

→ The Transformer is used here as a **feature extractor**, exactly as the assignment prescribes.

---

## 4. Transformer backbone specification (ViT-B/16)

Architecture figures below are taken from the Vision Transformer paper, *An Image is Worth 16x16 Words* ([arXiv:2010.11929](https://arxiv.org/abs/2010.11929)).

| Model | Layers | Hidden size D | MLP size | Heads | Params |
|---|---|---|---|---|---|
| **ViT-Base** | **12** | **768** | **3072** | **12** | **86M** |
| ViT-Large | 24 | 1024 | 4096 | 16 | 307M |
| ViT-Huge | 32 | 1280 | 5120 | 16 | 632M |

ViT-B/16 specifics:

| Parameter | Value |
|---|---|
| Patch size | **16 × 16** (the "/16" in ViT-B/16) |
| Training resolution | **224** |
| **Feature vector dimension** | **768** (= hidden size D) |
| Classification token | one `[CLS]` token prepended to the patch sequence; the last hidden state of this token is used as the image representation |

Notation in the paper: *"In what follows we use brief notation to indicate the model size and the input patch size: for instance, ViT-L/16 means the 'Large' variant with 16 × 16 input patch size."*

### Pretraining data and ImageNet accuracy of ViT-B/16

| Pretraining dataset | Size | ViT-B/16 ImageNet accuracy |
|---|---|---|
| ImageNet (ILSVRC-2012) | 1k classes, 1.3M images | **77.91** |
| **ImageNet-21k** | **21k classes, 14M images** | **83.97** |
| JFT-300M | 18k classes, 303M images | 84.15 |

The paper states the three pretraining datasets verbatim: *"We use the ILSVRC-2012 ImageNet dataset with 1k classes and 1.3M images ..., its superset ImageNet-21k with 21k classes and 14M images ..., and JFT (Sun et al., 2017) with 18k classes and 303M high-resolution images."*

→ **Use the ImageNet-21k checkpoint** for the feature extractor (83.97 vs. 77.91 for pure ImageNet-1k pretraining).

---

## 5. Metrics — and why no mAP

The assignment lists the report metrics for the task as accuracy, precision, recall, F1-score. For this 16-class problem:

| Used | Role |
|---|---|
| **Macro-F1** | Primary metric (16 classes; robust to class imbalance) |
| Per-class Precision / Recall / F1 | Identifies weak classes |
| **Confusion matrix 16×16** | Required — shows fresh ↔ rotten confusion within the same fruit |
| Balanced accuracy | Class-adjusted accuracy |
| Accuracy, weighted-F1 | Reported alongside, not as the primary metric |

| **Not used** | Reason |
|---|---|
| **mAP@50, mAP@50-95, IoU** | Detection metrics — they require bounding boxes. The two detection papers in the source pile report them only because they predict boxes (paper #1: "We achieved 72.3% weighted mAP on the test set"; paper #3: confidence 0.25 and "IoU threshold for NMS 0.45"). Single-label classification has neither. |

---

## 6. Pretrained weights — where to get them

All sources download automatically and require no credentials and no cloud-drive mount.

| Backbone | Library | Code |
|---|---|---|
| **ViT-B/16 (main)** | timm | `timm.create_model('vit_base_patch16_224.augreg_in21k_ft_in1k', pretrained=True)` |
| ViT-B/16 (alternative) | transformers | `ViTModel.from_pretrained('google/vit-base-patch16-224-in21k')` |
| ViT-B/16 (alternative) | torchvision | `vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1)` |
| Swin-T (optional) | timm | `timm.create_model('swin_tiny_patch4_window7_224', pretrained=True)` |
| CNN baselines | torchvision | `efficientnet_b0` / `resnet50` / `vgg16` with their `Weights` enums |

Notes grounded in the sources:

- The `google/vit-base-patch16-224-in21k` card states the model is *"pre-trained on ImageNet-21k (14 million images, 21,843 classes) at resolution 224x224"* and that it *"does not provide any fine-tuned heads, as these were zero'd by Google researchers. However, the model does include the pre-trained pooler, which can be used for downstream tasks (such as image classification)."* This is ideal for a frozen feature extractor, but it must not be described as a ready 1000-class classifier.
- timm renamed many model identifiers to tag form (e.g. `vit_base_patch16_224_in21k` → `vit_base_patch16_224.augreg_in21k_ft_in1k`). Loading a stale name silently yields random weights, which would invalidate every reported number. Verify `model.pretrained_cfg` before extraction.
- Always call `model.eval()`: timm returns models in train mode, which affects BatchNorm / Dropout.
- Use `forward_features(x)` to bypass the classifier head and global pooling.

---

## 7. Preprocessing for the Transformer

### 7.1 Resize

- The input side length must be **divisible by the patch size (16)**; 224 is the training resolution of ViT-B/16.
- Do **not** hardcode one transform for all backbones — normalisation constants differ per checkpoint:

| Backbone | mean | std |
|---|---|---|
| ViT-B/16 `google/vit-base-patch16-224-in21k` (HF) | `[0.5, 0.5, 0.5]` | `[0.5, 0.5, 0.5]` |
| ViT_B_16 (torchvision) | `[0.485, 0.456, 0.406]` | `[0.229, 0.224, 0.225]` |
| ResNet50 / VGG16 / EfficientNet-B0 (torchvision) | `[0.485, 0.456, 0.406]` | `[0.229, 0.224, 0.225]` |

Safest approach — let timm derive the transform from the model's own config:

```python
data_cfg = timm.data.resolve_data_config(model.pretrained_cfg)
transform = timm.data.create_transform(**data_cfg)   # returns correct input_size + mean/std
```

### 7.2 Split — deduplication must happen first

The dataset contains **12,335 augmented images generated from 3,200 original images** (rotation, flipping, zooming, shearing). Required order:

1. **Verify + EDA** — image dimensions, colour channels, class distribution, samples per class, corrupt files.
2. **Dedup** — MD5 (exact duplicates) + **pHash** (near-duplicates produced by augmentation).
3. **Assign `source_image_id`** — map every augmented image back to its original.
4. **Split** with `GroupShuffleSplit`, stratified, grouped by `source_image_id`; save and freeze `split.json` so every backbone shares one split.
5. **Augment the train split only**; keep valid / test at original images.

> **Data leakage warning.** Splitting the 12,335 images at random places augmented variants of the same original image in both train and test, inflating every reported metric. Deduplicate and group by `source_image_id` **before** splitting. The cleanest alternative is to split only the **3,200 originals** and generate your own augmentations for the train split.

---

## 8. Feature extraction and output files

```python
import torch, timm

model = timm.create_model('vit_base_patch16_224.augreg_in21k_ft_in1k', pretrained=True).eval()
with torch.no_grad():
    feats = model.forward_features(batch)     # ViT-B/16 -> 768-dim
```

Run the frozen backbone over the three frozen splits and persist:

```
features/
├── vit_b16_train.npy      # (N_train, 768)
├── vit_b16_val.npy
├── vit_b16_test.npy
├── labels_train.npy
├── labels_val.npy
└── labels_test.npy
```

<!-- TODO: team update — actual file names and shapes after the first run -->

---

## 9. Downstream classifier

Train on the saved features (Logistic Regression, SVM, Random Forest):

- The assignment requires a **comparison among different deep learning feature models** → run the Transformer against the CNN baselines (EfficientNet-B0, ResNet50, VGG16) on the **same frozen split**.
- Report macro-F1, per-class precision/recall/F1, and the 16×16 confusion matrix for each combination.
- Also report feature-extraction time and parameter count per backbone.

<!-- TODO: team update — replace with the actual results table (4 backbones x 3 classifiers) -->

---

## 10. How to run

Compile the report:

```bash
cd reports
pdflatex -interaction=nonstopmode Main.tex
pdflatex -interaction=nonstopmode Main.tex
```

> `pdflatex` is run twice so the table of contents and cross-references resolve correctly.

<!-- TODO: team update — notebook run instructions and exact library versions -->

### Notebook constraints (from the assignment)

- Google Colab notebook as the frontend; `Runtime -> Run all` must complete without errors.
- **No** mounting of personal cloud drives.
- Data downloaded from a **public link** written in the notebook and extracted inside Colab.
- Data preparation and library installation cells must be documented and run automatically.

---

## 11. Open items (pending team input)

| # | Item | Why it is still open |
|---|---|---|
| 1 | Per-class image counts | Not exposed on the dataset landing page; must be computed locally for the imbalance analysis |
| 2 | Whether the archive separates `original/` and `augmented/` | Determines whether the split runs on 3,200 or 12,335 images |
| 3 | Notebook / module file names | Not yet created |
| 4 | Results table, confusion matrix, error analysis | Pending the first full run |
| 5 | Team member names, student IDs, emails, task distribution and contribution % | Required by the assignment report |
| 6 | Instructor name, course code, submission deadline | Posted on the course LMS |

---

## 12. References

- Dosovitskiy et al. — *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale* — [arXiv:2010.11929](https://arxiv.org/abs/2010.11929)
- Sultana, N. et al. (2022) — *An extensive dataset for successful recognition of fresh and rotten fruits* — [PMC9469664](https://pmc.ncbi.nlm.nih.gov/articles/PMC9469664/)
- *Fresh and Rotten Fruits Classification Using CNN and Transfer Learning* — [Academia](https://www.academia.edu/93381812/Fresh_and_Rotten_Fruits_Classification_Using_CNN_and_Transfer_Learning)
- *Applied Sciences* (2021), 11(9), 4117 — [arXiv:2312.07482](https://arxiv.org/abs/2312.07482)
- Hanhe Lin et al. — *Detection of motorcycle helmet use* — [arXiv:1910.13232](https://arxiv.org/abs/1910.13232)
- Bhatia et al. — *Real-time pothole detection using yolo models* — [ScienceDirect](https://www.sciencedirect.com/science/article/pii/S2046043026000614)
- Dataset — [Mendeley Data bdd69gyhv8](https://data.mendeley.com/datasets/bdd69gyhv8/1)
- timm — [Quickstart](https://huggingface.co/docs/timm/quickstart)
- HuggingFace — [google/vit-base-patch16-224-in21k](https://huggingface.co/google/vit-base-patch16-224-in21k)
