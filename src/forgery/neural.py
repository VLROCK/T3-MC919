"""CNN and ViT semantic segmentation baselines and image-space inference.

The ViT uses the linear decoder studied in Segmenter (Strudel et al., ICCV
2021), not a classifier heatmap: every spatial patch token is supervised by
the segmentation loss. Network libraries are imported lazily so dataset and
classical commands do not require a PyTorch installation.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import copy
import math
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage


IMAGENET_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)


def normalization_parameters(config: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    cfg = config.get("model", config)
    family = cfg.get("family", config.get("method", "cnn"))
    # The selected AugReg ViT weights use Inception-style (0.5, 0.5)
    # normalization; the ResNet34 ImageNet weights use the usual ImageNet stats.
    default_mean = [0.5, 0.5, 0.5] if family == "vit" else IMAGENET_MEAN
    default_std = [0.5, 0.5, 0.5] if family == "vit" else IMAGENET_STD
    mean = np.asarray(cfg.get("mean", default_mean), dtype=np.float32)
    std = np.asarray(cfg.get("std", default_std), dtype=np.float32)
    if mean.shape != (3,) or std.shape != (3,) or not np.isfinite(mean).all() or not np.isfinite(std).all() or (std <= 0).any():
        raise ValueError("Model normalization needs three finite means and positive standard deviations.")
    return mean, std


@dataclass(frozen=True)
class Letterbox:
    original_height: int
    original_width: int
    resized_height: int
    resized_width: int
    top: int
    left: int

    def as_array(self) -> np.ndarray:
        return np.asarray([
            self.original_height, self.original_width,
            self.resized_height, self.resized_width, self.top, self.left,
        ], dtype=np.int64)

    @classmethod
    def from_array(cls, value: Any) -> "Letterbox":
        return cls(*(int(x) for x in value))


def letterbox_image(image: np.ndarray, size: int, mean=None, std=None) -> tuple[np.ndarray, np.ndarray, Letterbox]:
    """Return normalized CHW pixels, valid 1HW pixels, and reversible geometry."""
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("Expected an H x W x 3 uint8 RGB image.")
    if size < 32 or size % 32:
        raise ValueError("model.input_size must be a positive multiple of 32, at least 32.")
    height, width = image.shape[:2]
    scale = min(size / height, size / width)
    new_height = min(size, max(1, round(height * scale)))
    new_width = min(size, max(1, round(width * scale)))
    top, left = (size - new_height) // 2, (size - new_width) // 2
    resized = np.asarray(Image.fromarray(image).resize(
        (new_width, new_height), resample=Image.Resampling.BILINEAR,
    ), dtype=np.float32) / 255.0
    mean = IMAGENET_MEAN if mean is None else np.asarray(mean, dtype=np.float32)
    std = IMAGENET_STD if std is None else np.asarray(std, dtype=np.float32)
    if mean.shape != (3,) or std.shape != (3,) or not np.isfinite(mean).all() or not np.isfinite(std).all() or (std <= 0).any():
        raise ValueError("Invalid RGB normalization parameters.")
    normalized = (resized - mean) / std
    # Zero after normalization corresponds to ImageNet mean, not a black border.
    canvas = np.zeros((3, size, size), dtype=np.float32)
    canvas[:, top:top + new_height, left:left + new_width] = normalized.transpose(2, 0, 1)
    valid = np.zeros((1, size, size), dtype=np.float32)
    valid[:, top:top + new_height, left:left + new_width] = 1.0
    return canvas, valid, Letterbox(height, width, new_height, new_width, top, left)


def letterbox_mask(mask: np.ndarray, geometry: Letterbox, size: int) -> np.ndarray:
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != (geometry.original_height, geometry.original_width):
        raise ValueError("Mask dimensions do not match their image.")
    resized = np.asarray(Image.fromarray(mask.astype(np.uint8)).resize(
        (geometry.resized_width, geometry.resized_height), Image.Resampling.NEAREST,
    ), dtype=np.float32)
    canvas = np.zeros((1, size, size), dtype=np.float32)
    canvas[:, geometry.top:geometry.top + geometry.resized_height,
           geometry.left:geometry.left + geometry.resized_width] = resized
    return canvas


def restore_probability(probability: np.ndarray, geometry: Letterbox) -> np.ndarray:
    probability = np.asarray(probability, dtype=np.float32).squeeze()
    if probability.ndim != 2:
        raise ValueError("Expected a two-dimensional foreground probability map.")
    crop = probability[geometry.top:geometry.top + geometry.resized_height,
                       geometry.left:geometry.left + geometry.resized_width]
    if crop.shape != (geometry.resized_height, geometry.resized_width):
        raise ValueError("Prediction and letterbox geometry are inconsistent.")
    restored = Image.fromarray(crop).resize(
        (geometry.original_width, geometry.original_height), Image.Resampling.BILINEAR,
    )
    return np.clip(np.asarray(restored, dtype=np.float32), 0.0, 1.0)


def probability_to_instances(probability: np.ndarray, config: dict[str, Any] | None = None) -> list[np.ndarray]:
    """Convert semantic foreground to masks, with explicit instance limitations.

``components`` emits one mask per retained 8-connected component; ``all``
groups all retained components into a single potentially disconnected mask.
Neither policy can recover independent copy-move pairs in general. Choose the
policy from training annotation semantics and validation, never from test GT.
    """
    cfg = config or {}
    probability = np.asarray(probability, dtype=np.float32)
    if (probability.ndim != 2 or not np.isfinite(probability).all()
            or (probability < 0).any() or (probability > 1).any()):
        raise ValueError("Probability map must be finite, two-dimensional, and within [0, 1].")
    threshold = float(cfg.get("threshold", 0.5))
    min_fraction = float(cfg.get("min_area_fraction", 0.0001))
    if not 0 <= threshold <= 1 or not 0 <= min_fraction <= 1:
        raise ValueError("Threshold and minimum area fraction must be in [0, 1].")
    labels, count = ndimage.label(probability >= threshold, structure=np.ones((3, 3), dtype=np.uint8))
    min_pixels = max(int(cfg.get("min_area_pixels", 1)), math.ceil(probability.size * min_fraction))
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    retained = np.flatnonzero(sizes >= min_pixels)
    retained = retained[retained != 0]
    grouping = cfg.get("grouping", "components")
    if grouping == "all":
        if not len(retained):
            return []
        # One lookup per pixel avoids allocating a complete image for each
        # disconnected piece in a noisy foreground map.
        lookup = np.zeros(count + 1, dtype=bool)
        lookup[retained] = True
        return [lookup[labels]]
    if grouping != "components":
        raise ValueError("Neural grouping must be 'components' or 'all'.")
    maximum = int(cfg.get("max_instances", 64))
    if maximum < 1:
        raise ValueError("postprocess.max_instances must be positive.")
    # Engineering memory bound, independent of annotation information. Retain
    # largest components with label-order tie breaking for reproducibility.
    order = np.lexsort((retained, -sizes[retained]))
    return [labels == i for i in retained[order[:maximum]]]


def build_model(config: dict[str, Any], pretrained: bool | None = None):
    """Build a real segmentation network. ``pretrained=False`` permits offline QA."""
    try:
        import torch
        from torch import nn
        from torch.nn import functional as F
    except ImportError as exc:
        raise ImportError("Neural baselines require PyTorch; install the project's neural dependencies.") from exc
    cfg = config.get("model", config)
    family = cfg.get("family", config.get("method", "cnn"))
    use_pretrained = bool(cfg.get("pretrained", True)) if pretrained is None else pretrained
    size = int(cfg.get("input_size", 512))
    if size < 32 or size % 32:
        raise ValueError("model.input_size must be a multiple of 32, at least 32.")
    if family == "cnn":
        try:
            import segmentation_models_pytorch as smp
        except ImportError as exc:
            raise ImportError("The CNN baseline requires segmentation-models-pytorch.") from exc
        return smp.Unet(
            encoder_name=cfg.get("encoder", "resnet34"),
            encoder_weights="imagenet" if use_pretrained else None,
            decoder_channels=tuple(cfg.get("decoder_channels", [256, 128, 64, 32, 16])),
            in_channels=3, classes=1, activation=None,
        )
    if family == "dino":
        try:
            import timm
        except ImportError as exc:
            raise ImportError("DINO segmentation requires timm>=1.0.31; install the neural dependencies.") from exc

        class DinoSegmenter(nn.Module):
            """Spatial DINO tokens plus a small RGB-detail skip decoder.

            The public DINOv3 encoder is a timm Eva implementation with five
            prefix tokens. Read the encoder's prefix count rather than assuming
            that only the CLS token precedes the spatial patch grid.
            """
            def __init__(self):
                super().__init__()
                name = cfg.get("backbone", "vit_small_patch16_dinov3.lvd1689m")
                if "dinov" not in name:
                    raise ValueError("The DINO family requires an explicit DINOv2/DINOv3 backbone identifier.")
                try:
                    self.backbone = timm.create_model(
                        name, pretrained=use_pretrained, img_size=size,
                        num_classes=0, global_pool="",
                        drop_path_rate=float(cfg.get("drop_path_rate", 0.0)),
                    )
                except Exception as exc:
                    if not use_pretrained:
                        raise
                    raise RuntimeError(
                        "Could not load the configured public DINO backbone. Run scripts/cache_weights.py "
                        "--configs <the-same-config.yaml> on the internet-enabled headnode before submitting. "
                        "If Hugging Face requests access, accept the model terms and configure local HF "
                        "authentication; never put tokens in YAML or chat. There is no automatic backbone fallback."
                    ) from exc
                mean, std = normalization_parameters(config)
                metadata = self.backbone.pretrained_cfg
                if not (np.allclose(mean, metadata["mean"]) and np.allclose(std, metadata["std"])):
                    raise ValueError("DINO normalization differs from the configured public checkpoint metadata.")
                self.patch_size = self.backbone.patch_embed.patch_size
                channels = int(cfg.get("decoder_channels", 64))
                if channels < 16 or channels % 8:
                    raise ValueError("DINO decoder_channels must be a multiple of 8, at least 16.")
                self.projection = nn.Sequential(
                    nn.Conv2d(self.backbone.num_features, channels, 1, bias=False),
                    nn.GroupNorm(8, channels), nn.GELU(),
                )
                self.rgb_detail = nn.Sequential(
                    nn.Conv2d(3, 16, 3, stride=2, padding=1, bias=False),
                    nn.GroupNorm(4, 16), nn.GELU(),
                    nn.Conv2d(16, 32, 3, stride=2, padding=1, bias=False),
                    nn.GroupNorm(8, 32), nn.GELU(),
                )
                self.decoder = nn.Sequential(
                    nn.Conv2d(channels + 32, channels, 3, padding=1, bias=False),
                    nn.GroupNorm(8, channels), nn.GELU(),
                    nn.Conv2d(channels, 32, 3, padding=1, bias=False),
                    nn.GroupNorm(8, 32), nn.GELU(), nn.Conv2d(32, 1, 1),
                )

            def forward(self, inputs):
                if any(p.requires_grad for p in self.backbone.parameters()):
                    tokens = self.backbone.forward_features(inputs)
                else:
                    with torch.no_grad():
                        tokens = self.backbone.forward_features(inputs)
                tokens = tokens[:, self.backbone.num_prefix_tokens:, :]
                h = inputs.shape[-2] // self.patch_size[0]
                w = inputs.shape[-1] // self.patch_size[1]
                if tokens.shape[1] != h * w:
                    raise ValueError("DINO spatial token count differs from the patch grid.")
                dense = tokens.transpose(1, 2).reshape(inputs.shape[0], -1, h, w)
                dense = self.projection(dense)
                detail = self.rgb_detail(inputs)
                dense = F.interpolate(dense, size=detail.shape[-2:], mode="bilinear", align_corners=False)
                logits = self.decoder(torch.cat([dense, detail], dim=1))
                return F.interpolate(logits, size=inputs.shape[-2:], mode="bilinear", align_corners=False)

        return DinoSegmenter()
    if family == "vit":
        try:
            import timm
        except ImportError as exc:
            raise ImportError("The ViT baseline requires timm.") from exc

        class ViTLinearSegmenter(nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone = timm.create_model(
                    cfg.get("backbone", "vit_small_patch16_224.augreg_in21k_ft_in1k"),
                    pretrained=use_pretrained, img_size=size, num_classes=0,
                    global_pool="", drop_path_rate=float(cfg.get("drop_path_rate", 0.0)),
                )
                self.head = nn.Linear(self.backbone.num_features, 1)
                self.patch_size = self.backbone.patch_embed.patch_size

            def forward(self, inputs):
                tokens = self.backbone.forward_features(inputs)
                if tokens.ndim != 3:
                    raise ValueError("The configured ViT must expose B x tokens x channels features.")
                tokens = tokens[:, self.backbone.num_prefix_tokens:, :]
                height = inputs.shape[-2] // self.patch_size[0]
                width = inputs.shape[-1] // self.patch_size[1]
                if tokens.shape[1] != height * width:
                    raise ValueError("ViT spatial token count does not match its patch grid.")
                logits = self.head(tokens).transpose(1, 2).reshape(inputs.shape[0], 1, height, width)
                return F.interpolate(logits, size=inputs.shape[-2:], mode="bilinear", align_corners=False)

        return ViTLinearSegmenter()
    raise ValueError(f"Unknown neural model family: {family!r}")


def encoder_module(model):
    return model.backbone if hasattr(model, "backbone") else model.encoder


def configure_encoder_trainability(model, training_config: dict[str, Any], epoch: int) -> dict[str, int]:
    """Freeze warmup encoder, then optionally unfreeze only its last blocks.

    Epoch is zero-based. Missing encoder_unfreeze_last_blocks preserves the
    original CNN/ViT full-fine-tuning behavior. Zero keeps the encoder frozen.
    Frozen prefix/position embeddings stay frozen for the partial policy.
    """
    encoder = encoder_module(model)
    enabled = int(epoch) >= int(training_config.get("warmup_epochs", 3))
    partial = training_config.get("encoder_unfreeze_last_blocks")
    for parameter in encoder.parameters():
        parameter.requires_grad_(enabled and partial is None)
    if enabled and partial is not None:
        count = int(partial)
        blocks = getattr(encoder, "blocks", None)
        if count < 0 or blocks is None or count > len(blocks):
            raise ValueError("encoder_unfreeze_last_blocks must be between zero and the encoder block count.")
        if count:
            for block in list(blocks)[-count:]:
                for parameter in block.parameters():
                    parameter.requires_grad_(True)
            for name in ("norm", "fc_norm"):
                module = getattr(encoder, name, None)
                if module is not None:
                    for parameter in module.parameters():
                        parameter.requires_grad_(True)
    return {"encoder_trainable_parameters": sum(p.numel() for p in encoder.parameters() if p.requires_grad),
            "decoder_trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad)
             - sum(p.numel() for p in encoder.parameters() if p.requires_grad)}


def freeze_encoder_batchnorm(model) -> None:
    import torch
    for module in encoder_module(model).modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            module.eval()


def select_device(requested: str = "auto"):
    import torch
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable. Run on an allocated GPU node or explicitly choose CPU.")
    return device


def load_checkpoint(path: str | Path, map_location="cpu") -> dict[str, Any]:
    import torch
    # Only tensor/primitive state dictionaries are saved; arbitrary pickle globals
    # are deliberately not permitted when loading a supplied checkpoint.
    result = torch.load(path, map_location=map_location, weights_only=True)
    if not isinstance(result, dict) or "model_state" not in result or "config" not in result:
        raise ValueError("Unsupported checkpoint: expected model_state and config.")
    return result


class NeuralPredictor:
    def __init__(self, checkpoint: str | Path, device: str = "auto"):
        self.device = select_device(device)
        saved = load_checkpoint(checkpoint, map_location="cpu")
        self.config = copy.deepcopy(saved["config"])
        # A checkpoint is self-contained: inference must never fetch backbone weights.
        self.model = build_model(self.config, pretrained=False)
        self.model.load_state_dict(saved["model_state"], strict=True)
        self.model.to(self.device).eval()
        self.size = int(self.config["model"].get("input_size", 512))
        self.mean, self.std = normalization_parameters(self.config)
        self.amp = bool(self.config.get("training", {}).get("amp", True)) and self.device.type == "cuda"

    def predict_proba(self, image: np.ndarray) -> np.ndarray:
        import torch
        pixels, _, geometry = letterbox_image(image, self.size, self.mean, self.std)
        inputs = torch.from_numpy(pixels).unsqueeze(0).to(self.device)
        with torch.inference_mode(), torch.autocast(device_type=self.device.type, enabled=self.amp):
            logits = self.model(inputs)
            probability = logits.float().sigmoid()[0, 0].cpu().numpy()
        return restore_probability(probability, geometry)

    def predict(self, image: np.ndarray, config_override: dict[str, Any] | None = None) -> list[np.ndarray]:
        postprocess = copy.deepcopy(self.config.get("postprocess", {}))
        if config_override:
            postprocess.update(config_override.get("postprocess", config_override))
        return probability_to_instances(self.predict_proba(image), postprocess)


def predict_neural(image: np.ndarray, checkpoint: str | Path, device: str = "auto",
                   config_override: dict[str, Any] | None = None) -> list[np.ndarray]:
    """Convenience for one image. Reuse NeuralPredictor for a whole partition."""
    return NeuralPredictor(checkpoint, device=device).predict(image, config_override=config_override)
