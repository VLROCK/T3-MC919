import copy
import numpy as np
import pytest


@pytest.mark.neural
def test_real_dinov3_tokens_partial_training_decoder_and_checkpoint(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    from forgery.neural import build_model, configure_encoder_trainability, NeuralPredictor
    from forgery.training import segmentation_loss
    torch.set_num_threads(1)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    config = {"method": "dino", "model": {"family": "dino", "pretrained": False,
              "backbone": "vit_small_patch16_dinov3.lvd1689m", "input_size": 64,
              "decoder_channels": 16}, "training": {"amp": False, "warmup_epochs": 3,
              "encoder_unfreeze_last_blocks": 2}, "postprocess": {"grouping": "all"}}
    model = build_model(config, pretrained=False)
    assert model.backbone.num_prefix_tokens == 5
    counts = configure_encoder_trainability(model, config["training"], 0)
    assert counts["encoder_trainable_parameters"] == 0
    inputs = torch.randn(1, 3, 64, 64)
    outputs = model(inputs)
    target = torch.zeros_like(outputs); target[:, :, 10:30, 20:40] = 1
    segmentation_loss(outputs, target, torch.ones_like(target)).backward()
    assert all(p.grad is None for p in model.backbone.parameters())
    assert model.decoder[-1].weight.grad.abs().sum() > 0
    assert model.rgb_detail[0].weight.grad.abs().sum() > 0
    model.zero_grad(set_to_none=True)
    counts = configure_encoder_trainability(model, config["training"], 3)
    assert counts["encoder_trainable_parameters"] > 0
    assert not any(p.requires_grad for p in model.backbone.blocks[0].parameters())
    assert all(p.requires_grad for p in model.backbone.blocks[-1].parameters())
    assert not model.backbone.patch_embed.proj.weight.requires_grad
    segmentation_loss(model(inputs), target, torch.ones_like(target)).backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.backbone.blocks[-1].parameters())
    path = tmp_path / "dino.pt"
    saved_config = copy.deepcopy(config)
    saved_config["model"]["pretrained"] = True
    torch.save({"config": saved_config, "model_state": model.state_dict()}, path)
    predictor = NeuralPredictor(path, "cpu")
    proba = predictor.predict_proba(np.zeros((27, 109, 3), np.uint8))
    assert proba.shape == (27, 109) and np.isfinite(proba).all()
    assert 0 <= proba.min() <= proba.max() <= 1
    bad = copy.deepcopy(config); bad["model"]["mean"] = [.5, .5, .5]
    with pytest.raises(ValueError, match="normalization"):
        build_model(bad, pretrained=False)


@pytest.mark.neural
def test_explicit_dinov2_alternative_and_invalid_partial_policy():
    torch = pytest.importorskip("torch"); pytest.importorskip("timm")
    from forgery.neural import build_model, configure_encoder_trainability
    torch.set_num_threads(1)
    config = {"model": {"family": "dino", "backbone": "vit_small_patch14_dinov2.lvd142m",
                        "input_size": 224, "pretrained": False, "decoder_channels": 16}}
    model = build_model(config, pretrained=False)
    assert model(torch.zeros(1, 3, 224, 224)).shape == (1, 1, 224, 224)
    with pytest.raises(ValueError, match="encoder_unfreeze_last_blocks"):
        configure_encoder_trainability(model, {"warmup_epochs": 0, "encoder_unfreeze_last_blocks": 99}, 0)
