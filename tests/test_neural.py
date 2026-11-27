"""Offline neural checks; no pretrained weights or dataset downloads."""
import numpy as np
import pytest

from forgery.neural import (
    NeuralPredictor, build_model, letterbox_image, letterbox_mask,
    normalization_parameters, probability_to_instances, restore_probability,
)


def test_letterbox_restores_small_region_and_ignores_aspect_padding():
    image = np.zeros((83, 127, 3), dtype=np.uint8)
    mask = np.zeros(image.shape[:2], dtype=bool)
    mask[20:40, 30:50] = True
    pixels, valid, geometry = letterbox_image(image, 128)
    transformed = letterbox_mask(mask, geometry, 128)
    restored = restore_probability(transformed[0], geometry) >= 0.5
    assert pixels.shape == (3, 128, 128)
    assert valid[0, :geometry.top].sum() == 0
    intersection = np.logical_and(mask, restored).sum()
    union = np.logical_or(mask, restored).sum()
    assert intersection / union > 0.95


def test_noisy_probability_conversion_has_bounded_instance_count():
    probability = np.zeros((128, 128), dtype=np.float32)
    probability[::3, ::3] = 1
    assert len(probability_to_instances(probability, {"min_area_fraction": 0, "max_instances": 8})) == 8
    merged = probability_to_instances(probability, {"min_area_fraction": 0, "grouping": "all"})
    assert len(merged) == 1
    assert np.array_equal(merged[0], probability.astype(bool))
    with pytest.raises(ValueError, match="within"):
        probability_to_instances(probability + 1)


@pytest.mark.neural
@pytest.mark.parametrize("family", ["cnn", "vit"])
def test_real_network_forward_backward_and_safe_checkpoint(family, tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    pytest.importorskip("segmentation_models_pytorch")
    from forgery.training import segmentation_loss
    torch.set_num_threads(1)
    torch.manual_seed(7)
    config = {"method": family, "model": {"family": family, "input_size": 64, "pretrained": False},
              "training": {"amp": False}, "postprocess": {"min_area_fraction": 0}}
    model = build_model(config, pretrained=False)
    if family == "vit":
        mean, std = normalization_parameters(config)
        np.testing.assert_allclose(mean, model.backbone.pretrained_cfg["mean"])
        np.testing.assert_allclose(std, model.backbone.pretrained_cfg["std"])
    model.train()
    inputs = torch.randn(2, 3, 64, 64)
    target = torch.zeros(2, 1, 64, 64)
    target[1, :, 20:40, 20:40] = 1
    output = model(inputs)
    assert output.shape == target.shape
    loss = segmentation_loss(output, target, torch.ones_like(target))
    loss.backward()
    assert torch.isfinite(loss)
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    path = tmp_path / f"{family}.pt"
    torch.save({"model_state": model.state_dict(), "config": config}, path)
    predictor = NeuralPredictor(path, device="cpu")
    probability = predictor.predict_proba(np.zeros((41, 79, 3), dtype=np.uint8))
    assert probability.shape == (41, 79)
    assert np.isfinite(probability).all()
    assert probability.min() >= 0 and probability.max() <= 1


@pytest.mark.neural
def test_loss_trains_authentic_rejection_and_foreground_but_not_padding():
    torch = pytest.importorskip("torch")
    from forgery.training import segmentation_loss
    logits = torch.zeros(2, 1, 16, 16, requires_grad=True)
    target = torch.zeros_like(logits)
    target[1, 0, 6:10, 6:10] = 1
    valid = torch.zeros_like(logits)
    valid[:, :, 4:12, 4:12] = 1
    loss = segmentation_loss(logits, target, valid)
    loss.backward()
    assert torch.isfinite(loss)
    assert logits.grad[:, :, :4].abs().sum() == 0
    assert logits.grad[0, 0, 5, 5] > 0  # reduce foreground on an authentic image
    assert logits.grad[1, 0, 7, 7] < 0  # increase a true forged pixel
