"""Resource-conscious training using only train/validation manifests.

Checkpoint selection requires an injected official-metric callback. There is
deliberately no approximate replacement for the competition's S score here.
"""

from __future__ import annotations

import copy
import csv
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import tempfile
import time
from typing import Any, Callable

import numpy as np

from .neural import (
    Letterbox, build_model, configure_encoder_trainability, encoder_module, freeze_encoder_batchnorm,
    letterbox_image, letterbox_mask, load_checkpoint, normalization_parameters, probability_to_instances,
    restore_probability, select_device,
)


_WORKER_POOL_LIMITER = None


def seed_everything(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    # Warn rather than silently switch off training if a library has no
    # deterministic implementation of an operation on the allocated accelerator.
    torch.use_deterministic_algorithms(True, warn_only=True)


def _seed_worker(worker_id: int) -> None:
    global _WORKER_POOL_LIMITER
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "1"
    import torch
    value = torch.initial_seed() % (2 ** 32)
    np.random.seed(value)
    random.seed(value)
    # DataLoader workers should not each spawn their own CPU thread pool.
    torch.set_num_threads(1)
    try:
        import cv2
        cv2.setNumThreads(1)
    except ImportError:
        pass
    from threadpoolctl import threadpool_limits
    _WORKER_POOL_LIMITER = threadpool_limits(limits=1)


def _read_partition(path: Path, expected_split: str | None = None):
    from .data import load_manifest
    if path.stem.lower() == "test":
        raise ValueError("Neural training accepts only train and validation partitions; test is reserved for final evaluation.")
    frame = load_manifest(path)
    if "split" in frame and frame["split"].astype(str).str.lower().eq("test").any():
        raise ValueError("Test rows cannot be used for training or checkpoint selection.")
    if "split" in frame and expected_split is not None:
        if not frame["split"].astype(str).str.lower().eq(expected_split).all():
            raise ValueError(f"Expected only {expected_split!r} rows in {path}.")
    required = {"image_id", "case_id", "image_path", "mask_path", "label"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Manifest {path} lacks columns: {sorted(missing)}")
    if frame.empty or frame["image_id"].astype(str).duplicated().any():
        raise ValueError("Training/validation manifests must be nonempty with unique image_id values.")
    return frame


def _check_disjoint(train_frame, val_frame) -> None:
    for column in ("image_id", "case_id", "group_id", "sha256", "pixel_sha256"):
        if column in train_frame and column in val_frame:
            a = set(train_frame[column].dropna().astype(str)) - {""}
            b = set(val_frame[column].dropna().astype(str)) - {""}
            if a.intersection(b):
                raise ValueError(f"Leakage between train and validation in {column}.")


def _augment(image: np.ndarray, mask: np.ndarray, rng: np.random.Generator,
             cfg: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    if rng.random() < float(cfg.get("horizontal_flip", 0.5)):
        image, mask = np.flip(image, axis=1), np.flip(mask, axis=1)
    if rng.random() < float(cfg.get("vertical_flip", 0.5)):
        image, mask = np.flip(image, axis=0), np.flip(mask, axis=0)
    if rng.random() < float(cfg.get("rotate90", 0.5)):
        k = int(rng.integers(1, 4))
        image, mask = np.rot90(image, k), np.rot90(mask, k)
    if rng.random() < float(cfg.get("brightness_contrast_probability", 0.2)):
        contrast = float(cfg.get("contrast_limit", 0.1))
        brightness = float(cfg.get("brightness_limit", 0.1))
        alpha = 1.0 + rng.uniform(-contrast, contrast)
        beta = 255.0 * rng.uniform(-brightness, brightness)
        image = np.clip(alpha * image.astype(np.float32) + beta, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(image), np.ascontiguousarray(mask)


class ForgeryDataset:
    """A map-style PyTorch dataset, importable without importing PyTorch itself."""
    def __init__(self, frame, data_root: str | Path, config: dict[str, Any], augment: bool):
        if augment and ("split" not in frame or set(frame["split"].astype(str)) != {"train"}):
            raise ValueError("Training augmentation requires rows explicitly marked as train.")
        self.records = frame.to_dict("records")
        self.data_root = Path(data_root)
        self.size = int(config["model"].get("input_size", 512))
        self.mean, self.std = normalization_parameters(config)
        self.augment = augment
        self.augmentation = config.get("augmentation", {})
        if int(self.augmentation.get("version", 1)) not in {1, 2}:
            raise ValueError("augmentation.version must be 1 or 2.")
        if int(self.augmentation.get("version", 1)) == 2 and self.augmentation.get("modality_csv"):
            self._v2_modality_sha256 = _fingerprint(Path(self.augmentation["modality_csv"]).expanduser())
        self.seed = int(config.get("training", {}).get("seed", 42))
        self.epoch = 0
        self.authentic_indices = [i for i, row in enumerate(self.records) if not int(row["label"])]
        for name in ("synthetic_copy_move_probability", "compound_probability", "compound_hard_negative_probability", "cross_panel_copy_probability"):
            if not 0 <= float(self.augmentation.get(name, 0)) <= 1:
                raise ValueError(f"augmentation.{name} must be in [0, 1].")

    def __len__(self):
        return len(self.records)

    def _read_record(self, index):
        from .data import load_instance_masks, load_rgb, resolve_path
        row = self.records[index]
        image = load_rgb(resolve_path(self.data_root, row["image_path"]))
        height, width = image.shape[:2]
        raw_path = row.get("mask_path", "")
        has_mask = isinstance(raw_path, str) and bool(raw_path.strip())
        mask_path = resolve_path(self.data_root, raw_path) if has_mask else None
        masks = load_instance_masks(mask_path, height, width)
        union = np.logical_or.reduce(masks) if masks else np.zeros((height, width), dtype=bool)
        if bool(union.any()) != bool(int(row["label"])):
            raise ValueError(f"Class and annotation disagree for image_id={row['image_id']}.")
        return image, union

    @staticmethod
    def _identity_keys(record):
        return {f"{key}:{record[key]}" for key in ("image_id", "case_id", "group_id", "sha256", "pixel_sha256")
                if key in record and str(record[key]).strip().lower() not in {"", "nan", "none"}}

    def __getitem__(self, index):
        import torch
        row = self.records[index]
        image, union = self._read_record(index)
        if self.augment:
            # Epoch/index-based randomness remains reproducible across worker
            # counts and when continuing a checkpoint at an epoch boundary.
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, index]))
            from .augment import image_degradation
            if int(self.augmentation.get("version", 1)) == 2:
                from .augment_v2 import augment_v2_sample
                image, union = augment_v2_sample(self, index, image, union, rng)
            else:
                from .augment import compound_figure, copy_move_authentic
                p_copy = float(self.augmentation.get("synthetic_copy_move_probability", 0))
                if p_copy and not union.any() and rng.random() < p_copy:
                    image, union = copy_move_authentic(image, union, rng, self.augmentation)
                p_compound = float(self.augmentation.get("compound_probability", 0))
                if p_compound and rng.random() < p_compound:
                    negative = (not union.any() and rng.random() <
                                float(self.augmentation.get("compound_hard_negative_probability", .5)))
                    pool = self.authentic_indices if negative else list(range(len(self.records)))
                    samples = [(image, union)]
                    identities = self._identity_keys(row)
                    wanted = int(rng.choice([2, 4]))
                    for _ in range(48):
                        if len(samples) >= wanted or not pool:
                            break
                        donor = int(pool[int(rng.integers(len(pool)))])
                        keys = self._identity_keys(self.records[donor])
                        if keys & identities:
                            continue
                        samples.append(self._read_record(donor))
                        identities |= keys
                    image, union = compound_figure(samples, rng, self.size,
                                                   float(self.augmentation.get("cross_panel_copy_probability", 0)))
            image, union = _augment(image, union, rng, self.augmentation)
            image = image_degradation(image, rng, self.augmentation)
            if self.augmentation.get("native_panel_crop_probability", 0):
                from .panel_training import sample_panel
                image, union = sample_panel(image, union, rng, self.augmentation)
        pixels, valid, geometry = letterbox_image(image, self.size, self.mean, self.std)
        mask = letterbox_mask(union, geometry, self.size)
        return {
            "image": torch.from_numpy(pixels), "mask": torch.from_numpy(mask),
            "valid": torch.from_numpy(valid), "geometry": geometry.as_array(),
            "image_id": str(row["image_id"]),
        }


def segmentation_loss(logits, target, valid):
    """Per-image BCE + positive-image Dice; ignore padding in both terms."""
    import torch
    from torch.nn import functional as F
    logits = logits.float()
    target, valid = target.float(), valid.float()
    dims = (1, 2, 3)
    pixel_count = valid.sum(dim=dims).clamp_min(1.0)
    bce = (F.binary_cross_entropy_with_logits(logits, target, reduction="none") * valid).sum(dim=dims) / pixel_count
    probability = logits.sigmoid() * valid
    target = target * valid
    positives = target.sum(dim=dims)
    intersection = (probability * target).sum(dim=dims)
    dice_loss = 1.0 - (2.0 * intersection + 1e-6) / (probability.sum(dim=dims) + positives + 1e-6)
    dice_loss = torch.where(positives > 0, dice_loss, torch.zeros_like(dice_loss))
    # Empty foreground still receives BCE, discouraging false positives.
    return (0.5 * bce + 0.5 * dice_loss).mean()


def _fingerprint(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _validate_resume_configuration(saved: dict[str, Any], current: dict[str, Any]) -> None:
    """Keep a resumed best score comparable to every subsequent validation run."""
    allowed = {"epochs", "device", "workers", "torch_threads"}
    previous, requested = copy.deepcopy(saved), copy.deepcopy(current)
    for value in (previous, requested):
        for name in allowed:
            value.setdefault("training", {}).pop(name, None)

    def differences(a, b, prefix=""):
        if isinstance(a, dict) and isinstance(b, dict):
            changed = []
            for key in sorted(a.keys() | b.keys()):
                path = f"{prefix}.{key}" if prefix else str(key)
                if key not in a or key not in b:
                    changed.append(path)
                else:
                    changed.extend(differences(a[key], b[key], path))
            return changed
        return [prefix] if a != b else []

    changed = differences(previous, requested)
    if changed:
        raise ValueError(
            "Resume configuration changed in " + ", ".join(changed)
            + ". Only training.epochs/device/workers/torch_threads may change; use a new run for a different protocol."
        )


def _atomic_checkpoint(payload: dict[str, Any], path: Path) -> None:
    import torch
    with tempfile.NamedTemporaryFile(prefix=f".{path.name}-", suffix=".tmp", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _json_write(value: Any, path: Path) -> None:
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", prefix=".json-", dir=path.parent,
                                     suffix=".tmp", delete=False) as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        temporary = Path(handle.name)
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _rng_state() -> dict[str, Any]:
    import torch
    state = np.random.get_state()
    result = {
        "python": random.getstate(),
        "numpy": [state[0], state[1].tolist(), state[2], state[3], state[4]],
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        result["cuda"] = torch.cuda.get_rng_state_all()
    return result


def _restore_rng(state: dict[str, Any]) -> None:
    import torch
    random.setstate(state["python"])
    value = state["numpy"]
    np.random.set_state((value[0], np.asarray(value[1], dtype=np.uint32), value[2], value[3], value[4]))
    torch.set_rng_state(state["torch"].cpu())
    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])


def _environment(device) -> dict[str, Any]:
    import torch
    packages = {}
    for name in ("torch", "torchvision", "timm", "segmentation-models-pytorch", "numpy"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return {
        "packages": packages, "device": str(device), "cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK"),
    }


def _pretrained_provenance(config: dict[str, Any]) -> dict[str, Any]:
    cfg = config["model"]
    family = cfg.get("family", config.get("method", "cnn"))
    mean, std = normalization_parameters(config)
    return {
        "enabled": bool(cfg.get("pretrained", True)),
        "provider": "segmentation_models_pytorch" if family == "cnn" else "timm",
        "identifier": (f"{cfg.get('encoder', 'resnet34')}:imagenet" if family == "cnn"
                       else cfg.get("backbone", "vit_small_patch16_224.augreg_in21k_ft_in1k")),
        "competition_trained_weights": False,
        "normalization_mean": mean.tolist(), "normalization_std": std.tolist(),
        "encoder_unfreeze_last_blocks": config.get("training", {}).get("encoder_unfreeze_last_blocks"),
        "pretrained_data": cfg.get("pretrained_data", "ImageNet" if family == "cnn" else "see backbone identifier"),
        "source_url": cfg.get("source_url"),
        "note": "Generic public pretrained backbone only; segmentation decoder initialized randomly.",
    }


def _phase_learning_rates(epoch: int, cfg: dict[str, Any]) -> tuple[float, float]:
    warmup = int(cfg.get("warmup_epochs", 3))
    epochs = int(cfg.get("epochs", 30))
    if epoch < warmup:
        return 0.0, float(cfg.get("warmup_lr", 1e-3))
    remaining = max(1, epochs - warmup)
    progress = (epoch - warmup) / max(1, remaining - 1)
    factor = 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
    minimum = float(cfg.get("min_lr", 1e-6))
    return tuple(minimum + (float(cfg[name]) - minimum) * factor
                 for name in ("encoder_lr", "decoder_lr"))


def _validate(model, loader, frame, device, amp: bool, postprocess: dict[str, Any],
              callback: Callable, cache_dir: Path, probability_dtype: str):
    """Stream probabilities to disk; expose memory-mapped masks to the scorer."""
    import torch
    model.eval()
    predictions: dict[str, list[np.ndarray]] = {}
    mapped_arrays: list[np.memmap] = []
    index_rows: list[dict[str, str]] = []
    loss_total, images_total = 0.0, 0
    try:
        with torch.inference_mode():
            for batch in loader:
                images = batch["image"].to(device, non_blocking=True)
                target = batch["mask"].to(device, non_blocking=True)
                valid = batch["valid"].to(device, non_blocking=True)
                with torch.autocast(device_type=device.type, enabled=amp):
                    logits = model(images)
                    loss = segmentation_loss(logits, target, valid)
                count = images.shape[0]
                loss_total += float(loss) * count
                images_total += count
                maps = logits.float().sigmoid().cpu().numpy()[:, 0]
                for j, image_id in enumerate(batch["image_id"]):
                    geometry = Letterbox.from_array(batch["geometry"][j])
                    probability = restore_probability(maps[j], geometry)
                    masks = probability_to_instances(probability, postprocess)
                    key = hashlib.sha256(image_id.encode("utf-8")).hexdigest()
                    probability_path = cache_dir / f"{key}.npz"
                    np.savez_compressed(probability_path, probability=probability.astype(probability_dtype))
                    if masks:
                        mask_path = cache_dir / f"{key}.npy"
                        np.save(mask_path, np.stack(masks).astype(bool), allow_pickle=False)
                        mapped = np.load(mask_path, mmap_mode="r", allow_pickle=False)
                        mapped_arrays.append(mapped)
                        predictions[image_id] = [mapped[i] for i in range(mapped.shape[0])]
                    else:
                        predictions[image_id] = []
                    index_rows.append({"image_id": image_id, "probability_path": probability_path.name,
                                       "sha256": _fingerprint(probability_path)})
        if set(predictions) != set(frame["image_id"].astype(str)):
            raise ValueError("Validation predictions do not cover exactly the validation partition.")
        metrics = dict(callback(frame, predictions))
        if "S" not in metrics or not math.isfinite(float(metrics["S"])):
            raise ValueError("The official evaluator callback must return a finite 'S'.")
        if not 0 <= float(metrics["S"]) <= 1:
            raise ValueError("The official S score must be between zero and one.")
        metrics["validation_loss"] = loss_total / max(images_total, 1)
        with (cache_dir / "index.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["image_id", "probability_path", "sha256"])
            writer.writeheader()
            writer.writerows(index_rows)
        return metrics
    finally:
        predictions.clear()
        for mapped in mapped_arrays:
            mapped._mmap.close()


def train_neural(data_root: str | Path, train_csv: str | Path, val_csv: str | Path,
                 config: dict[str, Any], output_dir: str | Path, resume: str | Path | None = None,
                 evaluate_callback: Callable | None = None) -> Path:
    """Train one model; checkpoint selection always uses official validation S.

``evaluate_callback(validation_dataframe, predictions_by_image_id)`` must
return a dictionary with ``S`` computed by the unchanged official metric.
Callers configure metric provenance and CSV encoding in that callback.
    """
    if not callable(evaluate_callback):
        raise ValueError("Training requires an official-metric evaluate_callback; no proxy S is substituted.")
    import torch
    from torch.utils.data import DataLoader

    config = copy.deepcopy(config)
    augmentation = config.get("augmentation", {})
    if int(augmentation.get("version", 1)) == 2 and augmentation.get("modality_csv"):
        digest = _fingerprint(Path(augmentation["modality_csv"]).expanduser())
        if augmentation.get("modality_csv_sha256", digest) != digest:
            raise ValueError("Training modality CSV differs from its configured SHA256.")
        # Included in checkpoint config and resume validation, not just a path string.
        augmentation["modality_csv_sha256"] = digest
    cfg = config.setdefault("training", {})
    # Defaults are explicit here as well as in the YAMLs, allowing small offline
    # smoke configurations without changing the production files.
    for name, default in {"epochs": 30, "warmup_epochs": 3, "batch_size": 2,
                          "accumulation_steps": 8, "workers": 2, "seed": 42,
                          "encoder_lr": 1e-4, "decoder_lr": 3e-4}.items():
        cfg.setdefault(name, default)
    epochs, batch_size = int(cfg["epochs"]), int(cfg["batch_size"])
    accumulation, workers = int(cfg["accumulation_steps"]), int(cfg["workers"])
    if (epochs < 1 or batch_size < 1 or accumulation < 1 or workers < 0
            or int(cfg["warmup_epochs"]) < 0 or int(cfg.get("patience", 8)) < 1):
        raise ValueError("Invalid epoch, batch, accumulation, worker or warmup setting.")
    if any(float(cfg[name]) <= 0 for name in ("encoder_lr", "decoder_lr")):
        raise ValueError("Encoder and decoder learning rates must be positive.")
    if cfg.get("probability_dtype", "float32") not in ("float16", "float32"):
        raise ValueError("training.probability_dtype must be float16 or float32.")
    train_csv, val_csv, data_root = Path(train_csv), Path(val_csv), Path(data_root)
    train_frame = _read_partition(train_csv, expected_split="train")
    val_frame = _read_partition(val_csv, expected_split="val")
    _check_disjoint(train_frame, val_frame)
    fingerprints = {"train": _fingerprint(train_csv), "val": _fingerprint(val_csv)}
    augmentation = config.get("augmentation", {})
    if augmentation.get("native_panel_crop_probability", 0):
        # Layout changes invalidate a resumed panel-training experiment, while
        # unchanged legacy runs retain exactly their previous fingerprints.
        for name in ("panel_training.py", "matching_v2.py"):
            fingerprints["panel_augmentation_"+name] = _fingerprint(Path(__file__).with_name(name))
    if int(augmentation.get("version", 1)) == 2 and augmentation.get("modality_csv"):
        fingerprints["augmentation_modality_csv"] = _fingerprint(Path(augmentation["modality_csv"]).expanduser())
    output_dir = Path(output_dir).resolve()
    if resume and Path(resume).resolve().parent != output_dir:
        raise ValueError("Resume must use the checkpoint's existing run directory; copy the complete run directory to migrate it.")
    output_dir.mkdir(parents=True, exist_ok=True)
    if not resume and ((output_dir / "last.pt").exists() or (output_dir / "best.pt").exists()):
        raise FileExistsError("Output contains checkpoints; select a new run directory or explicitly resume.")
    device = select_device(cfg.get("device", "auto"))
    seed = int(cfg["seed"])
    seed_everything(seed)
    allocated_cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", max(1, workers + 1)))
    if workers >= allocated_cpus:
        raise ValueError("DataLoader workers must leave a CPU for the training process; lower training.workers.")
    main_threads = max(1, allocated_cpus - workers)
    torch.set_num_threads(max(1, min(main_threads, int(cfg.get("torch_threads", main_threads)))))
    environment = _environment(device)
    saved = load_checkpoint(resume, map_location="cpu") if resume else None
    if saved:
        if saved["config"]["model"] != config["model"]:
            raise ValueError("Resume model configuration differs from its checkpoint.")
        if saved.get("data_fingerprints") != fingerprints:
            raise ValueError("Resume manifests differ from the checkpoint's train/validation partitions.")
        if int(saved["config"]["training"]["seed"]) != seed:
            raise ValueError("Resume seed differs from its checkpoint.")
        _validate_resume_configuration(saved["config"], config)
        if not (output_dir / "best.pt").exists():
            if saved.get("best_epoch") == saved.get("epoch"):
                _atomic_checkpoint(saved, output_dir / "best.pt")
            else:
                raise FileNotFoundError("Resume also needs its best.pt checkpoint; keep both run checkpoints together.")
        else:
            best_saved = load_checkpoint(output_dir / "best.pt", map_location="cpu")
            if (best_saved.get("data_fingerprints") != fingerprints
                    or best_saved.get("best_epoch") != saved.get("best_epoch")
                    or best_saved["config"]["model"] != config["model"]):
                raise ValueError("The run's best checkpoint is inconsistent with the resume checkpoint.")
            _validate_resume_configuration(best_saved["config"], config)
    _json_write(config, output_dir / "config.json")
    _json_write({"environment": environment, "data_fingerprints": fingerprints,
                 "train_csv": str(train_csv.resolve()), "val_csv": str(val_csv.resolve()),
                 "resume": str(Path(resume).resolve()) if resume else None}, output_dir / "run_metadata.json")
    model = build_model(config, pretrained=False if saved else None)
    if saved:
        model.load_state_dict(saved["model_state"], strict=True)
    model.to(device)
    encoder = encoder_module(model)
    encoder_ids = {id(parameter) for parameter in encoder.parameters()}
    decoder_parameters = [parameter for parameter in model.parameters() if id(parameter) not in encoder_ids]
    optimizer = torch.optim.AdamW([
        {"params": list(encoder.parameters()), "lr": float(cfg["encoder_lr"]), "name": "encoder"},
        {"params": decoder_parameters, "lr": float(cfg["decoder_lr"]), "name": "decoder"},
    ], weight_decay=float(cfg.get("weight_decay", 1e-4)))
    use_amp = bool(cfg.get("amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    start_epoch, best_score, stale_epochs = 0, -1.0, 0
    history: list[dict[str, Any]] = []
    best_epoch = -1
    if saved:
        optimizer.load_state_dict(saved["optimizer_state"])
        scaler.load_state_dict(saved["scaler_state"])
        start_epoch = int(saved["epoch"]) + 1
        best_score, stale_epochs = float(saved["best_score"]), int(saved["stale_epochs"])
        best_epoch = int(saved["best_epoch"])
        history = saved.get("history", [])
        _restore_rng(saved["rng_state"])
    if start_epoch >= epochs:
        existing = output_dir / "best.pt"
        if existing.exists():
            return existing
        raise ValueError("Resume has already reached training.epochs; increase it or use the saved best checkpoint.")
    train_dataset = ForgeryDataset(train_frame, data_root, config, augment=True)
    val_dataset = ForgeryDataset(val_frame, data_root, config, augment=False)
    generator = torch.Generator()
    common = {"batch_size": batch_size, "num_workers": workers, "pin_memory": device.type == "cuda",
              "worker_init_fn": _seed_worker, "persistent_workers": False}
    if workers:
        common["prefetch_factor"] = 1
    train_loader = DataLoader(train_dataset, shuffle=True, generator=generator, **common)
    val_loader = DataLoader(val_dataset, shuffle=False, **common)
    best_cache = output_dir / "validation_probabilities"
    best_cache.mkdir(exist_ok=True)
    total_started = time.perf_counter()

    for epoch in range(start_epoch, epochs):
        epoch_started = time.perf_counter()
        train_dataset.epoch = epoch
        generator.manual_seed(seed + epoch)
        rates = _phase_learning_rates(epoch, cfg)
        for group, lr in zip(optimizer.param_groups, rates):
            group["lr"] = lr
        trainable_counts = configure_encoder_trainability(model, cfg, epoch)
        model.train()
        if cfg.get("freeze_encoder_bn", True):
            freeze_encoder_batchnorm(model)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        optimizer.zero_grad(set_to_none=True)
        loss_sum, image_count = 0.0, 0
        for batch_index, batch in enumerate(train_loader):
            images = batch["image"].to(device, non_blocking=True)
            target = batch["mask"].to(device, non_blocking=True)
            valid = batch["valid"].to(device, non_blocking=True)
            group_start = (batch_index // accumulation) * accumulation
            group_samples = min(accumulation * batch_size, len(train_dataset) - group_start * batch_size)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)
                loss = segmentation_loss(logits, target, valid)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(f"Nonfinite training loss at epoch {epoch + 1}, batch {batch_index}.")
            # Correctly weight a final incomplete batch/accumulation group.
            scaler.scale(loss * images.shape[0] / group_samples).backward()
            if (batch_index + 1) % accumulation == 0 or batch_index + 1 == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.get("gradient_clip", 1.0)))
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            loss_sum += float(loss.detach()) * images.shape[0]
            image_count += images.shape[0]
        with tempfile.TemporaryDirectory(prefix=".validation-", dir=output_dir) as temporary:
            cache_dir = Path(temporary)
            metrics = _validate(model, val_loader, val_frame, device, use_amp,
                                config.get("postprocess", {}), evaluate_callback, cache_dir,
                                cfg.get("probability_dtype", "float32"))
            score = float(metrics["S"])
            improved = score > best_score
            if improved:
                best_score, best_epoch, stale_epochs = score, epoch, 0
                # Only the best epoch's probabilities persist. File names are
                # derived from a hash of image_id; no path from a CSV is executed.
                for source in cache_dir.glob("*.npz"):
                    os.replace(source, best_cache / source.name)
                os.replace(cache_dir / "index.csv", best_cache / "index.csv")
                _json_write({"epoch": epoch + 1, "split": "val", "postprocess": config.get("postprocess", {}),
                             "val_csv_sha256": fingerprints["val"], "checkpoint_sha256": None,
                             "index_sha256": _fingerprint(best_cache / "index.csv"),
                             "probability_dtype": cfg.get("probability_dtype", "float32"),
                             "metrics": metrics}, best_cache / "metadata.json")
            else:
                stale_epochs += 1
        record = {
            "epoch": epoch + 1, "train_loss": loss_sum / image_count,
            "encoder_lr": rates[0], "decoder_lr": rates[1], **metrics,
            "epoch_seconds": time.perf_counter() - epoch_started,
            "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
            **trainable_counts,
        }
        history.append(record)
        payload = {
            "schema_version": 1, "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
            "scaler_state": scaler.state_dict(), "epoch": epoch, "best_epoch": best_epoch,
            "best_score": best_score, "stale_epochs": stale_epochs, "config": config,
            "data_fingerprints": fingerprints, "environment": environment, "rng_state": _rng_state(),
            "history": history, "pretrained_provenance": _pretrained_provenance(config),
        }
        _atomic_checkpoint(payload, output_dir / "last.pt")
        if improved:
            _atomic_checkpoint(payload, output_dir / "best.pt")
            cache_metadata_path = best_cache / "metadata.json"
            cache_metadata = json.loads(cache_metadata_path.read_text(encoding="utf-8"))
            cache_metadata["checkpoint_sha256"] = _fingerprint(output_dir / "best.pt")
            _json_write(cache_metadata, cache_metadata_path)
        _json_write(history, output_dir / "history.json")
        print(json.dumps(record, ensure_ascii=False, allow_nan=False), flush=True)
        if stale_epochs >= int(cfg.get("patience", 8)):
            break
    session_seconds = time.perf_counter() - total_started
    _json_write({"best_epoch": best_epoch + 1, "best_S": best_score,
                 "training_seconds": session_seconds,
                 "training_seconds_scope": "Alias of training_seconds_this_session; not cumulative across resumes.",
                 "training_seconds_this_session": session_seconds,
                 "training_seconds_this_session_scope": "Current training loop including checkpoint I/O; excludes setup and earlier sessions.",
                 "cumulative_epoch_seconds": sum(float(record["epoch_seconds"]) for record in history),
                 "cumulative_epoch_seconds_scope": "Completed epochs across sessions; excludes checkpoint I/O and setup.",
                 "epochs_completed": len(history), "checkpoint": "best.pt"}, output_dir / "training_summary.json")
    return output_dir / "best.pt"
