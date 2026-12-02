"""Post-hoc maps only; no optimizer, GT-conditioned target, or model training.

Eigen-CAM: Muhammad & Yeasin, IJCNN 2020, arXiv:2008.00299.
Grad-CAM: Selvaraju et al., ICCV 2017, arXiv:1610.02391.
"""
from __future__ import annotations

import numpy as np
from PIL import Image


def normalize_map(array):
    array = np.asarray(array, dtype=np.float32)
    if array.ndim != 2 or not np.isfinite(array).all():
        raise ValueError('A map must be a finite 2D array.')
    spread = float(np.ptp(array))
    return (array - array.min()) / spread if spread > 1e-12 else np.zeros_like(array)


def eigen_projection(features):
    """First spatial principal component; orient toward mean channel activation.

    PCA has a sign ambiguity. Resolve it by correlation with mean activation,
    then use a deterministic loading sign in the degenerate case. This is a
    class-agnostic feature visualization, not a forgery probability/attention.
    """
    features = np.asarray(features, dtype=np.float32)
    if features.ndim != 3 or not np.isfinite(features).all():
        raise ValueError('Expected finite C x H x W features.')
    channels, height, width = features.shape
    matrix = features.reshape(channels, -1).T
    centered = matrix - matrix.mean(axis=0, keepdims=True)
    if not np.any(centered):
        return np.zeros((height, width), np.float32)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    vector = vt[0]
    projection = centered @ vector
    orientation = float(projection @ (matrix.mean(axis=1) - matrix.mean()))
    if orientation < 0 or (abs(orientation) < 1e-10 and vector[np.argmax(np.abs(vector))] < 0):
        projection = -projection
    return normalize_map(np.maximum(projection.reshape(height, width), 0))


def undo_yolo_letterbox(heatmap, input_shape, original_shape):
    """Undo centered Ultralytics LetterBox using the actual network input size."""
    ih, iw = map(int, input_shape)
    height, width = map(int, original_shape)
    scale = min(ih / height, iw / width)
    rh, rw = round(height * scale), round(width * scale)
    top, left = (ih - rh) // 2, (iw - rw) // 2
    image = Image.fromarray(np.asarray(heatmap, np.float32)).resize((iw, ih), Image.Resampling.BILINEAR)
    crop = np.asarray(image)[top:top + rh, left:left + rw]
    if crop.shape != (rh, rw) or min(rh, rw) < 1:
        raise ValueError('Invalid YOLO letterbox geometry.')
    restored = Image.fromarray(crop).resize((width, height), Image.Resampling.BILINEAR)
    return normalize_map(np.asarray(restored))


def yolo_eigencam(detector, rgb, device='0', size=640):
    """Hook the SPPF backbone layer while running the detector's real preprocessing."""
    import torch
    network = detector.model
    candidates = [(i, module) for i, module in enumerate(network.model)
                  if module.__class__.__name__ == 'SPPF']
    if len(candidates) != 1:
        raise ValueError('Expected the single SPPF block of the frozen YOLOv8 backbone.')
    index, layer = candidates[0]
    captured = {}
    def before(module, arguments):
        captured['input_shape'] = list(arguments[0].shape[-2:])
    def after(module, arguments, output):
        if not isinstance(output, torch.Tensor) or output.ndim != 4 or output.shape[0] != 1:
            raise ValueError('Expected a single NCHW SPPF activation.')
        captured['features'] = output[0].detach().float().cpu().numpy()
    handles = [network.register_forward_pre_hook(before), layer.register_forward_hook(after)]
    try:
        detector.predict(source=np.ascontiguousarray(rgb[:, :, ::-1]), imgsz=int(size), device=device,
                         verbose=False, save=False, conf=.25, iou=.5, max_det=200)
    finally:
        for handle in handles:
            handle.remove()
    if 'features' not in captured or 'input_shape' not in captured:
        raise RuntimeError('YOLO activation hook was not executed.')
    heatmap = eigen_projection(captured['features'])
    result = undo_yolo_letterbox(heatmap, captured['input_shape'], rgb.shape[:2])
    return result, {'method': 'Eigen-CAM', 'layer': f'model.{index} (SPPF)',
                    'feature_shape': list(captured['features'].shape),
                    'network_input_shape': captured['input_shape'], 'class_specific': False,
                    'scope': 'learned layout/text features, not a forgery probability',
                    'normalization': 'per-image [0,1]; PCA sign aligned to mean activation'}


def segmentation_gradcam(model, layer, inputs, valid):
    """Grad-CAM of mean foreground logits; ROI is predicted, never taken from GT.

    If no valid pixel exceeds probability .5, use the highest 1% of valid logits.
    autograd.grad avoids accumulating parameter gradients or changing weights.
    """
    import torch
    from torch.nn import functional as F
    if model.training:
        raise ValueError('Grad-CAM requires an eval-mode model.')
    captured = {}
    handle = layer.register_forward_hook(lambda module, arguments, output: captured.update(features=output))
    try:
        with torch.enable_grad():
            inputs = inputs.detach().float().requires_grad_(True)
            logits = model(inputs)
            if logits.ndim != 4 or logits.shape[:2] != (1, 1) or valid.shape != logits.shape:
                raise ValueError('Expected one-channel segmentation logits and matching valid pixels.')
            roi = (logits.detach().sigmoid() >= .5) & valid.bool()
            kind = 'predicted_probability_at_least_0.5'
            if not roi.any():
                candidates = torch.nonzero(valid.reshape(-1).bool(), as_tuple=False).flatten()
                if not len(candidates):
                    raise ValueError('No valid input pixels.')
                count = max(1, int(np.ceil(.01 * len(candidates))))
                chosen = candidates[torch.topk(logits.detach().reshape(-1)[candidates], count).indices]
                roi = torch.zeros_like(logits, dtype=torch.bool)
                roi.reshape(-1)[chosen] = True
                kind = 'top_1_percent_valid_logits'
            target = logits[roi].mean()
            features = captured['features']
            gradient = torch.autograd.grad(target, features)[0]
            weights = gradient.mean(dim=(-2, -1), keepdim=True)
            cam = (weights * features).sum(dim=1, keepdim=True).relu()
            cam = F.interpolate(cam, logits.shape[-2:], mode='bilinear', align_corners=False)
            heatmap = normalize_map(cam[0, 0].detach().cpu().numpy())
            probability = logits[0, 0].detach().sigmoid().cpu().numpy()
            return heatmap, probability, {'method': 'Grad-CAM', 'target': kind,
                                          'target_pixels': int(roi.sum()), 'GT_used_for_target': False}
    finally:
        handle.remove()


def cnn_gradcam(predictor, rgb):
    import torch
    from .neural import letterbox_image, restore_probability
    if predictor.config['model'].get('family', 'cnn') != 'cnn':
        raise ValueError('The optional Grad-CAM checkpoint must be the CNN baseline.')
    pixels, valid, geometry = letterbox_image(rgb, predictor.size, predictor.mean, predictor.std)
    layer = predictor.model.encoder.layer4[-1]
    heatmap, probability, info = segmentation_gradcam(
        predictor.model, layer, torch.from_numpy(pixels)[None].to(predictor.device),
        torch.from_numpy(valid)[None].to(predictor.device))
    info.update(layer='encoder.layer4[-1]', scope='CNN segmentation baseline; not the final V3.1 pipeline')
    return restore_probability(heatmap, geometry), restore_probability(probability, geometry), info
