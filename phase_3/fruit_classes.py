"""Constants shared by the Phase 3/5/6 helpers.

They mirror phase_2/dataset.py (CLASSES, CLASS_TO_IDX, SPLITS) and phase_3/extract_features.py
(BACKBONES dims) but import NOTHING heavy (no torch), so evaluation works anywhere.
tests/test_feature_log.py checks they still match dataset.py when torch is installed.
"""
FRUITS = ("Apple", "Banana", "Grape", "Guava", "Jujube", "Orange", "Pomegranate", "Strawberry")
CLASSES = sorted(f"{state}{fruit}" for state in ("Fresh", "Rotten") for fruit in FRUITS)  # 16, sorted
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
SPLITS = ("train", "val", "test")
AUG_SUFFIX = "_augmented"

# The 4 backbones named in phase_2/dataset.py ("MobileNetV2, EfficientNet-B0, ResNet50, ViT-B/16").
TEAM_BACKBONES = ("mobilenet_v2", "efficientnet_b0", "resnet50", "vit_b16")
# Expected feature dim per registered backbone in phase_3/extract_features.py (BACKBONES).
EXPECTED_DIM = {"mobilenet_v2": 1280, "efficientnet_b0": 1280, "resnet50": 2048,
                "swin_t": 768, "vit_b16_tv": 768, "vit_b16": 768}


def is_fresh_idx(i: int) -> bool:
    return CLASSES[i].startswith("Fresh")


def fruit_of(i: int) -> str:
    return CLASSES[i].replace("Fresh", "").replace("Rotten", "")
