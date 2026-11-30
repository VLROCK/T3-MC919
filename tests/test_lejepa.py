"""Numerical fidelity, partition isolation and engineering QA of the SSL pilot."""
from argparse import Namespace
import copy
import json

import numpy as np
import pandas as pd
import pytest
import yaml

torch = pytest.importorskip("torch")
from forgery import ssl_lejepa as ssl
from test_cli import experiment


@pytest.fixture(autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def numpy_sigreg(projected, directions, knots=17, t_max=3.):
    directions = directions / np.linalg.norm(directions, axis=0, keepdims=True)
    grid = np.linspace(0., t_max, knots)
    target = np.exp(-grid**2 / 2.)
    # Explicit loops deliberately independent of torch's einsum/dimension path.
    statistics = []
    for view in projected:
        for k in range(directions.shape[1]):
            values = [float(np.dot(example, directions[:, k])) for example in view]
            ecf = np.array([np.exp(1j * t * np.array(values)).mean() for t in grid])
            squared_error = np.abs(ecf - target)**2
            statistics.append(2. * np.trapezoid(squared_error * target, grid) * len(view))
    return np.mean(statistics)


def test_sigreg_matches_independent_ecf_quadrature_and_gradients():
    rng = np.random.default_rng(17)
    z = rng.normal(size=(2, 7, 5)).astype(np.float32)
    directions = rng.normal(size=(5, 11)).astype(np.float32)
    tensor = torch.tensor(z, requires_grad=True)
    actual = ssl.SIGReg(sketches=11)(tensor, torch.tensor(directions))
    assert actual.item() == pytest.approx(numpy_sigreg(z, directions), rel=3e-6, abs=1e-6)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        mixed = ssl.SIGReg(sketches=11)(tensor, torch.tensor(directions))
    assert mixed.dtype == torch.float32 and torch.equal(mixed, actual)
    actual.backward()
    assert torch.isfinite(tensor.grad).all() and tensor.grad.abs().sum() > 0
    index, delta = (0, 2, 1), 2e-3
    left, right = z.copy(), z.copy()
    left[index] -= delta; right[index] += delta
    finite_difference = (numpy_sigreg(right, directions) - numpy_sigreg(left, directions)) / (2 * delta)
    assert tensor.grad[index].item() == pytest.approx(finite_difference, rel=1e-2, abs=2e-4)


def test_sigreg_is_per_view_not_pooled_batch_and_penalizes_collapse():
    directions = torch.eye(3)
    regularizer = ssl.SIGReg()
    z = torch.tensor([[[1., 2., 3.], [2., 1., 0.]], [[-1., -2., -3.], [-2., -1., 0.]]])
    average_per_view = .5 * sum(regularizer(view[None], directions) for view in z)
    assert torch.allclose(regularizer(z, directions), average_per_view)
    assert not torch.allclose(regularizer(z, directions), regularizer(z.flatten(0, 1)[None], directions))
    torch.manual_seed(9)
    gaussian = torch.randn(2, 1024, 3)
    collapsed = torch.zeros_like(gaussian)
    assert regularizer(collapsed, directions) > 50 * regularizer(gaussian, directions)


def test_invariance_backpropagates_to_both_views_without_teacher():
    projected = torch.randn(2, 8, 5, requires_grad=True)
    objective, invariant, gaussian = ssl.lejepa_loss(projected, ssl.SIGReg(sketches=7), .05)
    assert torch.allclose(objective, .95 * invariant + .05 * gaussian)
    objective.backward()
    assert all(projected.grad[v].abs().sum() > 0 for v in range(2))
    with pytest.raises(ValueError, match="real_batch"):
        ssl.SIGReg()(projected[:, :1])


def test_ssl_authorizes_only_canonical_authentic_training_partition(experiment, tmp_path):
    root, splits = experiment
    rows = ssl.authentic_training_rows(splits / "train.csv", splits)
    assert set(rows.split) == {"train"} and rows.label.astype(int).eq(0).all()
    assert set(rows.image_path.str.split("/").str[1]) == {"authentic"}
    with pytest.raises(ValueError, match="canonical"):
        ssl.authentic_training_rows(splits / "val.csv", splits)
    forged_name = tmp_path / "train.csv"
    forged_name.write_bytes((splits / "test.csv").read_bytes())
    with pytest.raises(ValueError, match="canonical"):
        ssl.authentic_training_rows(forged_name, splits)
    dataset = ssl.PairedTrainingCrops(rows, root, 32)
    first = dataset[0]
    assert first.shape == (2, 3, 32, 32) and torch.isfinite(first).all()
    assert torch.equal(first, dataset[0])
    dataset.epoch = 1
    assert not torch.equal(first, dataset[0])
    invalid = rows.copy(); invalid["split"] = "diagnostic"
    with pytest.raises(ValueError, match="authentic train"):
        ssl.PairedTrainingCrops(invalid, root)


def test_collapse_diagnostics_report_projector_rank():
    collapsed = ssl.representation_diagnostics(torch.zeros(128, 8))
    normal = ssl.representation_diagnostics(torch.randn(128, 8))
    assert collapsed["collapse_flag"] and collapsed["effective_rank"] == 0
    assert not normal["collapse_flag"] and normal["effective_rank"] > 5


def test_tiny_training_checkpoint_resume_and_frozen_descriptor(tmp_path, monkeypatch):
    """One synthetic engineering step with a tiny substitute, not a real training run."""
    from PIL import Image
    class TinyEncoder(torch.nn.Module):
        num_features = 8
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 8, 1)
        def forward(self, x):
            return self.conv(x).mean(dim=(-2, -1))
    monkeypatch.setattr(ssl, "build_encoder", lambda config, pretrained=False: TinyEncoder())
    root = tmp_path / "data"
    rows = []
    for i in range(32):
        image = np.random.default_rng(i).integers(0, 256, (32, 40, 3), dtype=np.uint8)
        path = root / "train_images/authentic" / f"{i:03d}.png"
        path.parent.mkdir(parents=True, exist_ok=True); Image.fromarray(image).save(path)
        rows.append({"image_id": str(i), "image_path": f"train_images/authentic/{i:03d}.png",
                     "group_id": f"g{i}", "label": 0, "split": "train"})
    frame = pd.DataFrame(rows)
    monkeypatch.setattr(ssl, "authentic_training_rows", lambda *args: frame)
    monkeypatch.setattr(ssl, "verify_manifest_files", lambda *args: None)
    config = yaml.safe_load((ssl.Path(__file__).resolve().parents[1] / "configs/lejepa.yaml").read_text())
    config["training"].update(epochs=1, workers=0, threads=1, amp=False)
    config["sigreg"].update(sketches=8, knots=5)
    path = tmp_path / "config.yaml"; path.write_text(yaml.safe_dump(config))
    train_csv = tmp_path / "train.csv"; frame.to_csv(train_csv, index=False)
    initial = tmp_path / "initial.pt"
    torch.save({"kind": "generic_resnet18_imagenet", "backbone": config["model"]["backbone"],
                "encoder_state": TinyEncoder().state_dict()}, initial)
    initial.with_suffix(".json").write_text(json.dumps({"sha256": ssl.file_hash(initial),
        "backbone": config["model"]["backbone"], "generic_pretraining": "ImageNet-1k"}))
    args = Namespace(config=path, train_csv=train_csv, split_dir=tmp_path, data_root=root,
                     output_dir=tmp_path / "output", initial_weights=initial, device="cpu", resume=None)
    ssl.train(args)
    summary = json.loads((args.output_dir / "training_summary.json").read_text())
    assert summary["epochs_completed"] == 1 and summary["downstream_evaluated"] is False
    saved = torch.load(args.output_dir / "best.pt", weights_only=True)
    assert saved["kind"] == "lejepa_encoder" and saved["selection"]["authentic_train_cases"] == 32
    frozen = ssl.FrozenLeJEPAEncoder(args.output_dir / "best.pt")
    vector = frozen.encode(np.ones((20, 40, 3), np.uint8) * 127)
    assert vector.shape == (8,) and np.linalg.norm(vector) == pytest.approx(1.)
    assert all(not p.requires_grad for p in frozen.encoder.parameters())
    generic_control = ssl.FrozenLeJEPAEncoder(initial)
    assert generic_control.checkpoint_kind == "generic_resnet18_imagenet"
    assert generic_control.encode(np.ones((20, 40, 3), np.uint8) * 127).shape == vector.shape
    args.resume = args.output_dir / "last.pt"
    ssl.train(args)  # A finished run resumes without repeating its epoch.
    resumed = json.loads((args.output_dir / "history.json").read_text())
    assert len(resumed) == 1
    provenance = json.loads((args.output_dir / "provenance.json").read_text())
    assert provenance["labels_used_in_ssl_objective"] is False
    assert provenance["labels_used_to_filter_sources"] is True
    # A deadline reached before one completed epoch must not fabricate best.pt.
    config["training"]["max_seconds"] = 1e-12
    path.write_text(yaml.safe_dump(config))
    args.resume, args.output_dir = None, tmp_path / "time_limited"
    ssl.train(args)
    limited = json.loads((args.output_dir / "training_summary.json").read_text())
    assert limited["time_limit_reached"] and limited["checkpoint"] is None
    assert not (args.output_dir / "best.pt").exists()


def test_pilot_refuses_fake_effective_sigreg_batch(tmp_path):
    config = yaml.safe_load((ssl.Path(__file__).resolve().parents[1] / "configs/lejepa.yaml").read_text())
    config["training"].update(batch_size=2, accumulation_steps=16)
    path = tmp_path / "invalid.yaml"; path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="actual batch32"):
        ssl.train(Namespace(config=path))
