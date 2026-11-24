from __future__ import annotations

import argparse
from typing import Any, Callable, Dict

import pandas as pd
import torch
from PIL import Image
from torchvision import models, transforms
from torchvision.transforms import InterpolationMode

try:
    import timm
    import timm.data
    HAS_TIMM = True
except ImportError:
    HAS_TIMM = False

#backbone
BACKBONE_REGISTRY: Dict[str, Dict[str, Any]] = {
    # main
    "mobilenet_v2": {
        "display_name": "MobileNetV2",
        "library": "torchvision",
        "weights_enum": models.MobileNet_V2_Weights.IMAGENET1K_V1,
        "weights_name": "MobileNet_V2_Weights.IMAGENET1K_V1",
        "timm_name": None,
        "feature_dim": 1280,
        "params_m": 3.50,
        "acc_top1": 71.878,
        "role": "Main (CNN Lightweight)",
    },
    "efficientnet_b0": {
        "display_name": "EfficientNet-B0",
        "library": "torchvision",
        "weights_enum": models.EfficientNet_B0_Weights.IMAGENET1K_V1,
        "weights_name": "EfficientNet_B0_Weights.IMAGENET1K_V1",
        "timm_name": None,
        "feature_dim": 1280,
        "params_m": 5.29,
        "acc_top1": 77.692,
        "role": "Main (CNN Baseline)",
    },
    "vit_b16": {
        "display_name": "ViT-B/16 (timm augreg_in21k_ft_in1k)",
        "library": "timm",
        "weights_enum": models.ViT_B_16_Weights.IMAGENET1K_V1,
        "weights_name": "vit_base_patch16_224.augreg_in21k_ft_in1k",
        "timm_name": "vit_base_patch16_224.augreg_in21k_ft_in1k",
        "feature_dim": 768,
        "params_m": 85.80,  # num_classes=0 (86.57M with 1k head)
        "acc_top1": 84.53,  # timm ImageNet-1k fine-tuned top-1 accuracy (83.97 in original ViT paper)
        "role": "Main (Transformer)",
    },
    "vit_b16_tv": {
        "display_name": "ViT-B/16 (Torchvision IMAGENET1K_V1)",
        "library": "torchvision",
        "weights_enum": models.ViT_B_16_Weights.IMAGENET1K_V1,
        "weights_name": "ViT_B_16_Weights.IMAGENET1K_V1",
        "timm_name": None,
        "feature_dim": 768,
        "params_m": 86.57,
        "acc_top1": 81.072,
        "role": "Alternative (Transformer TV)",
    },
    # optional
    "resnet50": {
        "display_name": "ResNet50",
        "library": "torchvision",
        "weights_enum": models.ResNet50_Weights.IMAGENET1K_V1,
        "weights_name": "ResNet50_Weights.IMAGENET1K_V1",
        "timm_name": None,
        "feature_dim": 2048,
        "params_m": 25.56,
        "acc_top1": 76.130,
        "role": "Optional (CNN Residual)",
    },
    "swin_t": {
        "display_name": "Swin-T",
        "library": "torchvision",
        "weights_enum": models.Swin_T_Weights.IMAGENET1K_V1,
        "weights_name": "Swin_T_Weights.IMAGENET1K_V1",
        "timm_name": "swin_tiny_patch4_window7_224",
        "feature_dim": 768,
        "params_m": 28.29,
        "acc_top1": 81.474,
        "role": "Optional (Hierarchical Transformer)",
    },
}

BACKBONE_ALIASES: Dict[str, str] = {
    "mobilenet": "mobilenet_v2",
    "mobilenetv2": "mobilenet_v2",
    "mobilenet_v2": "mobilenet_v2",
    "efficientnet": "efficientnet_b0",
    "efficientnetb0": "efficientnet_b0",
    "efficientnet_b0": "efficientnet_b0",
    "vit": "vit_b16",
    "vit_b_16": "vit_b16",
    "vit_b16": "vit_b16",
    "vit_base_patch16_224": "vit_b16",
    "vit_base_patch16_224.augreg_in21k_ft_in1k": "vit_b16",
    "vit_b16_tv": "vit_b16_tv",
    "resnet": "resnet50",
    "resnet50": "resnet50",
    "swin": "swin_t",
    "swin_t": "swin_t",
    "swin_tiny_patch4_window7_224": "swin_t",
}

MAIN_BACKBONES = ["vit_b16", "mobilenet_v2", "efficientnet_b0"]


def resolve_backbone_key(backbone_name: str) -> str:
    #change a backbone name or alias to its canonical registry key
    key = backbone_name.strip().lower()
    if key not in BACKBONE_ALIASES:
        valid = ", ".join(sorted(BACKBONE_REGISTRY.keys()))
        raise ValueError(f"Unknown backbone '{backbone_name}'. Valid options: {valid}")
    return BACKBONE_ALIASES[key]


#transform
def get_backbone_transform(
        backbone_name: str = "vit_b16",
        use_timm_for_vit: bool = True,
        is_training_finetune: bool = False,
) -> Callable[[Image.Image], torch.Tensor]:
    #Returns the exact preprocessing transform required by the specified pretrained backbone.
    key = resolve_backbone_key(backbone_name)
    if key == "vit_b16" and not use_timm_for_vit:
        key = "vit_b16_tv"

    spec = BACKBONE_REGISTRY[key]

    #timm ViT-B/16 (`vit_base_patch16_224.augreg_in21k_ft_in1k`)
    if spec["library"] == "timm":
        if HAS_TIMM:
            model_stub = timm.create_model(spec["timm_name"], pretrained=False, num_classes=0)
            data_cfg = timm.data.resolve_data_config(model_stub.pretrained_cfg)
            return timm.data.create_transform(**data_cfg, is_training=is_training_finetune)
        else:
            if is_training_finetune:
                return transforms.Compose([
                    transforms.RandomResizedCrop(224, interpolation=InterpolationMode.BICUBIC),
                    transforms.RandomHorizontalFlip(),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
                ])
            return transforms.Compose([
                transforms.Resize(248, interpolation=InterpolationMode.BICUBIC),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ])

    # torchvision `weights.transforms()`
    weights = spec["weights_enum"]
    base_transform = weights.transforms()

    if not is_training_finetune:
        return base_transform

    return transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        base_transform,
    ])


#transform Metadata Inspection & Denormalization Utilities
def get_transform_metadata(backbone_name: str, use_timm_for_vit: bool = True) -> Dict[str, Any]:
    """Extracts structured metadata (resize_size, crop_size, interpolation, mean, std)."""
    key = resolve_backbone_key(backbone_name)
    if key == "vit_b16" and not use_timm_for_vit:
        key = "vit_b16_tv"

    spec = BACKBONE_REGISTRY[key]
    t = get_backbone_transform(key, use_timm_for_vit=use_timm_for_vit, is_training_finetune=False)

    if spec["library"] == "torchvision":
        resize_size = getattr(t, "resize_size", [256])[0]
        crop_size = getattr(t, "crop_size", [224])[0]
        interp = getattr(t, "interpolation", InterpolationMode.BILINEAR).name.lower()
        mean = tuple(round(float(x), 3) for x in getattr(t, "mean", [0.485, 0.456, 0.406]))
        std = tuple(round(float(x), 3) for x in getattr(t, "std", [0.229, 0.224, 0.225]))
    else:
        resize_size = 248  # int(224 / 0.9)
        crop_size = 224
        interp = "bicubic"
        mean = (0.5, 0.5, 0.5)
        std = (0.5, 0.5, 0.5)

    return {
        "Key": key,
        "Backbone": spec["display_name"],
        "Role": spec["role"],
        "Library": spec["library"],
        "Weights / Checkpoint": spec["weights_name"],
        "Resize": resize_size,
        "Crop Size": f"{crop_size}x{crop_size}",
        "Interpolation": interp,
        "Mean (R, G, B)": mean,
        "Std (R, G, B)": std,
        "Feature Dim": spec["feature_dim"],
        "Params (M)": spec["params_m"],
        "ImageNet Acc@1 (%)": spec["acc_top1"],
    }


def build_transforms_summary_table() -> pd.DataFrame:
    #dataframe of all team backbones and transforms
    rows = [
        get_transform_metadata(k, use_timm_for_vit=(k != "vit_b16_tv"))
        for k in BACKBONE_REGISTRY.keys()
    ]
    return pd.DataFrame(rows)


def denormalize_tensor(
        tensor: torch.Tensor,
        backbone_name: str = "vit_b16",
        use_timm_for_vit: bool = True,
) -> torch.Tensor:
    #reverses channel-wise normalization on a (C, H, W) or (B, C, H, W) tensor
    meta = get_transform_metadata(backbone_name, use_timm_for_vit=use_timm_for_vit)
    mean = torch.tensor(meta["Mean (R, G, B)"], dtype=tensor.dtype, device=tensor.device)
    std = torch.tensor(meta["Std (R, G, B)"], dtype=tensor.dtype, device=tensor.device)

    if tensor.ndim == 3:
        mean = mean.view(3, 1, 1)
        std = std.view(3, 1, 1)
    elif tensor.ndim == 4:
        mean = mean.view(1, 3, 1, 1)
        std = std.view(1, 3, 1, 1)
    else:
        raise ValueError(f"Expected 3D or 4D tensor, got shape {tuple(tensor.shape)}")

    return torch.clamp(tensor * std + mean, 0.0, 1.0)

