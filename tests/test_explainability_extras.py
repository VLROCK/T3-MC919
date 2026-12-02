import numpy as np
import pytest

from forgery.explainability_extras import (eigen_projection, normalize_map, undo_yolo_letterbox,
                                           segmentation_gradcam, yolo_eigencam)


def test_eigenmap_localizes_rank_one_signal_and_constant_map_stays_empty():
    signal = np.zeros((8, 12), np.float32)
    signal[2:6, 4:9] = 3
    features = np.stack([signal, 2 * signal, 3 * signal])
    cam = eigen_projection(features)
    assert cam.shape == signal.shape and cam[3, 5] == 1 and cam[0, 0] == 0
    assert not eigen_projection(np.ones((4, 8, 12), np.float32)).any()
    with pytest.raises(ValueError):
        normalize_map(np.full((2, 2), np.nan))


def test_activation_restore_removes_letterbox_padding():
    # 32 x 96 image is centered in 96 x 96 input with 32 padded rows per side.
    cam = np.zeros((96, 96), np.float32)
    cam[40:56, 24:72] = 1
    restored = undo_yolo_letterbox(cam, (96, 96), (32, 96))
    assert restored.shape == (32, 96)
    assert restored[16, 48] == 1 and restored[0, 0] == 0


@pytest.mark.neural
def test_gradcam_has_no_weight_updates_or_accumulated_gradients():
    torch = pytest.importorskip('torch')
    torch.set_num_threads(1)
    class TinySeg(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.feature = torch.nn.Conv2d(3, 4, 1)
            self.head = torch.nn.Conv2d(4, 1, 1)
            torch.nn.init.constant_(self.feature.weight, .2)
            torch.nn.init.constant_(self.feature.bias, .1)
            torch.nn.init.constant_(self.head.weight, .2)
            torch.nn.init.constant_(self.head.bias, .1)
        def forward(self, x):
            return self.head(self.feature(x).relu())
    model = TinySeg().eval()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    inputs = torch.rand(1, 3, 16, 24)
    heatmap, probability, info = segmentation_gradcam(model, model.feature, inputs, torch.ones(1, 1, 16, 24))
    assert heatmap.shape == probability.shape == (16, 24)
    assert np.isfinite(heatmap).all() and 0 <= heatmap.min() <= heatmap.max() <= 1
    assert info['GT_used_for_target'] is False and info['target'] == 'predicted_probability_at_least_0.5'
    assert not model.feature._forward_hooks
    assert all(parameter.grad is None for parameter in model.parameters())
    assert all(torch.equal(before[k], value) for k, value in model.state_dict().items())
    with torch.no_grad():
        model.head.bias.fill_(-100)
    _, _, fallback = segmentation_gradcam(model, model.feature, inputs, torch.ones(1, 1, 16, 24))
    assert fallback['target'] == 'top_1_percent_valid_logits'
    with pytest.raises(ValueError):
        segmentation_gradcam(model, model.feature, inputs, torch.ones(1, 1, 1, 1))
    assert not model.feature._forward_hooks


@pytest.mark.neural
def test_real_yolov8_hook_and_native_geometry_offline(monkeypatch, tmp_path):
    torch = pytest.importorskip('torch')
    torch.set_num_threads(1)
    monkeypatch.setenv('YOLO_OFFLINE', 'True')
    monkeypatch.setenv('YOLO_AUTOINSTALL', 'False')
    monkeypatch.setenv('YOLO_CONFIG_DIR', str(tmp_path / 'yolo'))
    (tmp_path / 'yolo').mkdir()
    pytest.importorskip('ultralytics')
    from ultralytics import YOLO
    detector = YOLO('yolov8n.yaml')
    image = np.random.default_rng(7).integers(0, 256, (50, 130, 3), dtype=np.uint8)
    result, info = yolo_eigencam(detector, image, device='cpu', size=64)
    assert result.shape == image.shape[:2] and np.isfinite(result).all()
    assert info['layer'] == 'model.9 (SPPF)' and not info['class_specific']
    assert not detector.model._forward_pre_hooks
    assert not detector.model.model[9]._forward_hooks
