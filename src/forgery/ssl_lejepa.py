"""Optional train-only LeJEPA adaptation; produces embeddings, never forgery masks.

Independent implementation of the ECF/SIGReg formula in Balestriero & LeCun,
arXiv:2511.08544. The reference minimal example uses per-view statistics,
256 unit directions and symmetric trapezoidal quadrature on [0,3].
This small paired-crop domain-adaptation experiment is not its ImageNet recipe.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
from io import BytesIO
import importlib.metadata
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
import torch
from torch import nn

from .cli import file_hash, read_config, write_json
from .data import audit_splits, load_manifest, load_rgb, resolve_path, verify_manifest_files

PAPER = "https://arxiv.org/abs/2511.08544"
REFERENCE = "https://github.com/galilai-group/lejepa/blob/main/MINIMAL.md"
IMAGENET_MEAN = np.array([.485, .456, .406], np.float32)
IMAGENET_STD = np.array([.229, .224, .225], np.float32)


class SIGReg(nn.Module):
    """N-weighted integrated squared ECF error, averaged over views/sketches.

    Input [V,N,D], with the empirical distribution formed over real examples N,
    independently for each view. Accumulating gradients does not increase N.
    Passing directions [D,K] supports an independent deterministic numerical test.
    """
    def __init__(self, sketches=256, knots=17, t_max=3.):
        super().__init__()
        if sketches < 1 or knots < 3 or t_max <= 0:
            raise ValueError("Positive sketches/t_max and at least three knots required.")
        self.sketches = int(sketches)
        t = torch.linspace(0., float(t_max), int(knots), dtype=torch.float32)
        self.register_buffer("t", t)
        self.register_buffer("gaussian_cf", torch.exp(-.5 * t.square()))
        self.register_buffer("window", torch.exp(-.5 * t.square()))

    def forward(self, projected, directions=None):
        if projected.ndim != 3 or projected.shape[1] < 2 or projected.shape[2] < 1:
            raise ValueError("SIGReg needs [views, real_batch>=2, dimensions].")
        # Characteristic functions and quadrature stay float32 under AMP.
        x = projected.float()
        if not torch.isfinite(x).all():
            raise ValueError("Nonfinite SSL projections.")
        if directions is None:
            directions = torch.randn(x.shape[-1], self.sketches, device=x.device)
        directions = directions.to(device=x.device, dtype=x.dtype)
        if directions.ndim != 2 or directions.shape[0] != x.shape[-1] or not torch.isfinite(directions).all():
            raise ValueError("Expected finite [dimensions, sketches] directions.")
        norms = directions.norm(dim=0, keepdim=True)
        if torch.any(norms <= 0):
            raise ValueError("Sketch directions cannot be zero.")
        directions = directions / norms
        with torch.autocast(device_type=x.device.type, enabled=False):
            phases = torch.einsum("vnd,dk->vnk", x, directions).unsqueeze(-1) * self.t
        real_cf, imag_cf = phases.cos().mean(dim=1), phases.sin().mean(dim=1)
        error = (real_cf - self.gaussian_cf).square() + imag_cf.square()
        integral = 2. * torch.trapezoid(error * self.window, self.t, dim=-1)
        return x.shape[1] * integral.mean()


def lejepa_loss(projected, regularizer, mixing=.05, directions=None):
    if not 0. < float(mixing) < 1. or projected.ndim != 3 or projected.shape[0] < 2:
        raise ValueError("LeJEPA needs at least two views and mixing strictly between 0 and 1.")
    z = projected.float()
    invariant = (z - z.mean(dim=0, keepdim=True)).square().mean()
    gaussian = regularizer(z, directions=directions)
    return (1. - mixing) * invariant + mixing * gaussian, invariant, gaussian


def authentic_training_rows(train_csv, split_dir):
    """Authorize only the immutable canonical train partition, then select label0.

    Validation/test CSVs are checked as metadata for partition consistency only;
    no image/mask from either partition is opened by this function or training.
    """
    train_csv, split_dir = Path(train_csv), Path(split_dir)
    canonical = split_dir / "train.csv"
    if file_hash(train_csv) != file_hash(canonical):
        raise ValueError("SSL requires the unchanged canonical train.csv.")
    inventory = load_manifest(split_dir / "manifest.csv")
    audit_splits(inventory)
    supplied = load_manifest(train_csv)
    if "split" not in supplied or set(supplied.split.astype(str)) != {"train"}:
        raise ValueError("SSL may not consume validation, test or supplemental rows.")
    expected = inventory[inventory.split.astype(str) == "train"]
    pd.testing.assert_frame_equal(supplied.sort_values("image_id").reset_index(drop=True),
                                  expected.sort_values("image_id").reset_index(drop=True), check_dtype=False)
    selected = supplied[supplied.label.astype(int) == 0].copy()
    if selected.empty:
        raise ValueError("No authentic training images.")
    if not selected.image_path.astype(str).map(lambda p: Path(p.replace("\\", "/")).parts[:2] == ("train_images", "authentic")).all():
        raise ValueError("SSL sources must be original train_images/authentic files.")
    return selected.sort_values("image_id").drop_duplicates("group_id").reset_index(drop=True)


def _shared_crop(image, rng, size):
    w, h = image.size
    for _ in range(10):
        area = w * h * rng.uniform(.5, 1.)
        ratio = rng.uniform(.8, 1.25)
        cw, ch = round(np.sqrt(area * ratio)), round(np.sqrt(area / ratio))
        if 1 <= cw <= w and 1 <= ch <= h:
            x = int(rng.integers(0, w-cw+1)); y = int(rng.integers(0, h-ch+1))
            return image.crop((x, y, x+cw, y+ch)).resize((size, size), Image.Resampling.BICUBIC)
    side = min(w, h)
    return image.crop(((w-side)//2, (h-side)//2, (w+side)//2, (h+side)//2)).resize((size, size), Image.Resampling.BICUBIC)


def _view(crop, rng):
    view = crop.copy()
    if rng.random() < .5:
        view = ImageOps.mirror(view)
    if rng.random() < .5:
        view = ImageOps.flip(view)
    if rng.random() < .5:
        view = view.rotate(int(rng.integers(0, 4)) * 90)
    for enhancer in (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color):
        view = enhancer(view).enhance(float(rng.uniform(.8, 1.2)))
    if rng.random() < .2:
        view = ImageOps.grayscale(view).convert("RGB")
    if rng.random() < .1:
        view = view.filter(ImageFilter.GaussianBlur(float(rng.uniform(.1, 1.))))
    if rng.random() < .1:
        buffer = BytesIO()
        view.save(buffer, format="JPEG", quality=int(rng.integers(85, 101)))
        buffer.seek(0)
        with Image.open(buffer) as compressed:
            view = compressed.convert("RGB").copy()
    array = np.asarray(view, dtype=np.float32) / 255.
    return torch.from_numpy(np.ascontiguousarray(((array - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)))


class PairedTrainingCrops(torch.utils.data.Dataset):
    def __init__(self, rows, data_root, size=224, seed=42):
        if set(rows.split.astype(str)) != {"train"} or rows.label.astype(int).ne(0).any():
            raise ValueError("Paired SSL crops require authentic train rows only.")
        self.rows, self.root = rows.reset_index(drop=True), Path(data_root)
        self.size, self.seed, self.epoch = int(size), int(seed), 0

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows.iloc[index]
        rgb = load_rgb(resolve_path(self.root, row.image_path))
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, int(index)]))
        crop = _shared_crop(Image.fromarray(rgb), rng, self.size)
        return torch.stack([_view(crop, rng), _view(crop, rng)])


def build_encoder(config, pretrained=False):
    import timm
    name = config.get("model", {}).get("backbone", "resnet18.a1_in1k")
    if name != "resnet18.a1_in1k":
        raise ValueError("This bounded pilot explicitly supports resnet18.a1_in1k only.")
    return timm.create_model(name, pretrained=pretrained, num_classes=0, global_pool="avg")


class SSLNetwork(nn.Module):
    def __init__(self, config, pretrained=False):
        super().__init__()
        self.encoder = build_encoder(config, pretrained)
        dimensions = int(config.get("model", {}).get("projection_dim", 128))
        if not 16 <= dimensions <= 256:
            raise ValueError("Pilot projection dimension must stay between 16 and 256.")
        self.projector = nn.Sequential(nn.Linear(self.encoder.num_features, 1024),
                                       nn.BatchNorm1d(1024), nn.GELU(), nn.Linear(1024, dimensions))

    def forward(self, views):
        n, v = views.shape[:2]
        encoded = self.encoder(views.flatten(0, 1))
        projected = self.projector(encoded).reshape(n, v, -1).transpose(0, 1)
        return encoded, projected


def representation_diagnostics(features):
    x = features.detach().float().cpu()
    centered = x - x.mean(dim=0, keepdim=True)
    covariance = centered.T @ centered / max(1, len(x)-1)
    variance = covariance.diag().clamp_min(0)
    eigenvalues = torch.linalg.eigvalsh(covariance).clamp_min(0)
    distribution = eigenvalues / eigenvalues.sum().clamp_min(1e-12)
    effective_rank = torch.exp(-(distribution * distribution.clamp_min(1e-12).log()).sum())
    offdiag = covariance - torch.diag(variance)
    return {"n_samples": len(x), "dimensions": x.shape[1], "std_mean": float(variance.sqrt().mean()),
            "std_min": float(variance.sqrt().min()), "effective_rank": float(effective_rank) if float(variance.sum()) > 0 else 0.,
            "offdiagonal_covariance_rms": float(offdiag.square().mean().sqrt()),
            "collapse_flag": bool(float(variance.sqrt().mean()) < 1e-4)}


class FrozenLeJEPAEncoder:
    """Optional crop descriptor, accepting adapted or generic initialization state.

    Both paths use identical preprocessing for a fair downstream control.
    No mask/detection threshold is implied by either checkpoint kind.
    """
    def __init__(self, checkpoint, device="cpu"):
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved.get("kind") == "generic_resnet18_imagenet":
            self.config = {"model": {"backbone": saved["backbone"], "input_size": 224}}
        elif saved.get("kind") == "lejepa_encoder" and saved.get("schema_version") == 1:
            self.config = saved["config"]
        else:
            raise ValueError("Expected a LeJEPA encoder checkpoint.")
        self.checkpoint_kind, self.checkpoint_sha256 = saved["kind"], file_hash(checkpoint)
        self.encoder = build_encoder(self.config, pretrained=False)
        self.encoder.load_state_dict(saved["encoder_state"], strict=True)
        self.device = torch.device(device)
        self.encoder.to(self.device).eval().requires_grad_(False)
        self.size = int(self.config["model"].get("input_size", 224))

    def encode(self, image):
        # One caller-provided panel/crop; inference uses no random transformations.
        rgb = np.asarray(image)
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3:
            raise ValueError("Expected a uint8 RGB panel/crop.")
        resized = Image.fromarray(rgb).resize((self.size, self.size), Image.Resampling.BICUBIC)
        array = (np.asarray(resized, np.float32) / 255. - IMAGENET_MEAN) / IMAGENET_STD
        tensor = torch.from_numpy(np.ascontiguousarray(array.transpose(2, 0, 1))).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            vector = self.encoder(tensor).float()[0]
            vector = vector / vector.norm().clamp_min(1e-12)
        return vector.cpu().numpy()


def train(args):
    config = read_config(args.config)
    cfg = config["training"]
    epochs, batch_size = int(cfg["epochs"]), int(cfg["batch_size"])
    if not 1 <= epochs <= 20 or batch_size != 32 or int(cfg.get("accumulation_steps", 1)) != 1:
        raise ValueError("Bounded pilot requires epochs<=20, actual batch32 and no gradient accumulation.")
    if not 0 < float(cfg["max_seconds"]) <= 10200:
        raise ValueError("Internal training budget must be positive and at most 2h50m.")
    if int(config["model"]["input_size"]) != 224:
        raise ValueError("The bounded pilot uses input_size224.")
    torch.set_num_threads(min(4, int(cfg.get("threads", 4))))
    rows = authentic_training_rows(args.train_csv, args.split_dir)
    cap = int(cfg.get("max_authentic_images", 1665))
    if not 32 <= cap <= 1665:
        raise ValueError("Pilot authentic-image cap must be in [32,1665].")
    # Deterministic subset if a later inventory contains more eligible originals.
    if len(rows) > cap:
        rows = rows.sample(n=cap, random_state=int(cfg["seed"])).sort_values("image_id").reset_index(drop=True)
    verify_manifest_files(rows, args.data_root)
    if len(rows) < batch_size:
        raise ValueError("At least one full batch32 of authentic train cases is required.")
    initialization_hash = file_hash(args.initial_weights)
    initial_metadata = read_config(args.initial_weights.with_suffix(".json"))
    if (initial_metadata.get("sha256") != initialization_hash
            or initial_metadata.get("backbone") != config["model"]["backbone"]
            or initial_metadata.get("generic_pretraining") != "ImageNet-1k"):
        raise ValueError("Generic initialization provenance changed; run/check the explicit prefetch.")
    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()) and not args.resume:
        raise FileExistsError("Preserve this SSL experiment; use --resume or a new output-dir.")
    if args.resume and (args.resume.resolve() != output / "last.pt" or not (output / "best.pt").is_file()):
        raise ValueError("Resume requires last.pt and best.pt in the same existing experiment directory.")
    output.mkdir(parents=True, exist_ok=True)
    rows.to_csv(output / "ssl_sources.csv", index=False)
    source_hash = file_hash(output / "ssl_sources.csv")
    selection = {"train_csv_sha256": file_hash(args.train_csv), "ssl_sources_sha256": source_hash,
                 "config": config, "authentic_train_cases": len(rows),
                 "initial_weights_sha256": initialization_hash}
    device = torch.device(args.device)
    if device.type == "cuda" and (not torch.cuda.is_available() or torch.cuda.device_count() != 1):
        raise ValueError("The SSL job requires exactly one visible GPU.")
    seed = int(cfg["seed"])
    torch.manual_seed(seed)
    network = SSLNetwork(config, pretrained=False).to(device)
    optimizer = torch.optim.AdamW([
        {"params": network.encoder.parameters(), "lr": float(cfg["encoder_lr"])},
        {"params": network.projector.parameters(), "lr": float(cfg["projector_lr"])}], weight_decay=float(cfg["weight_decay"]))
    start_epoch, history = 0, []
    if args.resume:
        saved = torch.load(args.resume, map_location="cpu", weights_only=True)
        if saved.get("selection") != selection or saved.get("kind") != "lejepa_resume":
            raise ValueError("Resume data/config mismatch.")
        network.load_state_dict(saved["network_state"], strict=True)
        optimizer.load_state_dict(saved["optimizer_state"])
        start_epoch, history = saved["epochs_completed"], saved["history"]
    else:
        # Cached generic ImageNet state is loaded explicitly; batch jobs are offline.
        initial = args.initial_weights.resolve()
        generic = torch.load(initial, map_location="cpu", weights_only=True)
        if generic.get("kind") != "generic_resnet18_imagenet" or generic.get("backbone") != config["model"]["backbone"]:
            raise ValueError("Initial weights must be the explicitly prefetched generic ResNet18.")
        network.encoder.load_state_dict(generic["encoder_state"], strict=True)
    dataset = PairedTrainingCrops(rows, args.data_root, 224, seed)
    regularizer = SIGReg(**config["sigreg"]).to(device)
    started = time.perf_counter()
    best = min((r["ssl_loss"] for r in history), default=float("inf"))
    # Keep initial weight provenance in both resume/checkpoint records.
    write_json(output / "config.json", config)
    write_json(output / "provenance.json", {**selection, "paper": PAPER, "reference": REFERENCE,
               "source_sha256": file_hash(Path(__file__)), "local_test_opened": False,
               "labels_used_in_ssl_objective": False, "labels_used_to_filter_sources": True,
               "source_filter": "authentic train only",
               "note": "Train labels select authentic sources; no forgery/validation labels enter the objective.",
               "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
               "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
               "packages": {name: importlib.metadata.version(name) for name in ("torch", "torchvision", "timm", "numpy")},
               "trainable_parameters": sum(p.numel() for p in network.parameters() if p.requires_grad),
               "started_utc": datetime.now(timezone.utc).isoformat()})
    stopped = False
    amp = bool(cfg.get("amp", True)) and device.type == "cuda"
    for epoch in range(start_epoch, epochs):
        dataset.epoch = epoch
        torch.manual_seed(seed + epoch)
        generator = torch.Generator().manual_seed(seed + epoch)
        loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True,
                num_workers=min(2, int(cfg.get("workers", 2))), generator=generator, pin_memory=device.type == "cuda")
        network.train()
        totals, samples, descriptors = np.zeros(3), 0, []
        epoch_start = time.perf_counter()
        for views in loader:
            if time.perf_counter()-started >= float(cfg["max_seconds"]):
                stopped = True
                break
            views = views.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp, dtype=torch.bfloat16):
                _, projected = network(views)
            with torch.autocast(device_type=device.type, enabled=False):
                loss, invariant, gaussian = lejepa_loss(projected.float(), regularizer, float(config["mixing"]))
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite SSL loss; preserve artifacts and diagnose.")
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in network.parameters()):
                raise FloatingPointError("Nonfinite SSL gradient.")
            optimizer.step()
            totals += np.array([loss.item(), invariant.item(), gaussian.item()])
            samples += 1
            if sum(len(x) for x in descriptors) < 256:
                descriptors.append(projected.detach().float().transpose(0, 1).flatten(0, 1).cpu())
        if stopped:
            break  # Last completed-epoch checkpoint is retained; partial epoch is not selected.
        values = totals / max(1, samples)
        row = {"epoch": epoch+1, "ssl_loss": float(values[0]), "invariance_loss": float(values[1]),
               "sigreg_loss": float(values[2]), "steps": samples, "real_batch_size": batch_size,
               "epoch_seconds": time.perf_counter()-epoch_start,
               "projection_diagnostics": representation_diagnostics(torch.cat(descriptors)[:256])}
        history.append(row)
        payload = {"kind": "lejepa_encoder", "schema_version": 1, "config": copy.deepcopy(config),
                   "encoder_state": network.encoder.state_dict(), "projector_state": network.projector.state_dict(),
                   "selection": selection, "epoch": epoch+1, "selection_metric": "mean train SSL loss only"}
        if row["ssl_loss"] < best:
            best = row["ssl_loss"]
            torch.save(payload, output / "best.pt")
        torch.save({"kind": "lejepa_resume", "selection": selection, "epochs_completed": epoch+1,
                    "network_state": network.state_dict(), "optimizer_state": optimizer.state_dict(), "history": history}, output / "last.pt")
        write_json(output / "history.json", history)
        print(json.dumps(row), flush=True)
    write_json(output / "training_summary.json", {"epochs_completed": len(history), "requested_epochs": epochs,
               "time_limit_reached": stopped, "training_seconds_this_session": time.perf_counter()-started,
               "best_train_ssl_loss": None if not history else best, "checkpoint": "best.pt" if history else None,
               "downstream_evaluated": False, "note": "SSL loss/collapse diagnostics do not establish forgery generalization."})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/lejepa.yaml"))
    parser.add_argument("--train-csv", type=Path, default=Path("splits/train.csv"))
    parser.add_argument("--split-dir", type=Path, default=Path("splits"))
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--initial-weights", type=Path, default=Path(".cache/lejepa/resnet18_imagenet.pt"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/lejepa_v1"))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--resume", type=Path)
    train(parser.parse_args(argv))


if __name__ == "__main__":
    main()
