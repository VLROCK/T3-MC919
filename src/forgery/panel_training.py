"""Opt-in, label-independent native panel sampling for supervised training."""
from __future__ import annotations
import numpy as np


def sample_panel(image, union, rng, config):
    """Crop pixels and labels identically; allow legitimate negative panel crops.

    Selection uses image layout only, never chooses a panel because GT is inside.
    Missing layout retains the full image. Labels outside a chosen crop are
    intentionally absent, as in panel inference; no relabeling or resizing here.
    """
    from .matching_v2 import propose_regions_native
    probability = float(config.get('native_panel_crop_probability', 0))
    if not 0 <= probability <= 1:
        raise ValueError('native_panel_crop_probability must be in [0,1].')
    if probability == 0 or rng.random() >= probability:
        return image, union
    regions = propose_regions_native(image, {'matching': config.get('panel_layout', {})})
    panels = regions[1:]
    if not panels:
        return image, union
    # Area weighting avoids over-sampling narrow label strips.
    areas = np.asarray([(b[2]-b[0])*(b[3]-b[1]) for b in panels], dtype=float)
    x0, y0, x1, y1 = panels[int(rng.choice(len(panels), p=areas/areas.sum()))]
    return np.ascontiguousarray(image[y0:y1, x0:x1]), np.ascontiguousarray(union[y0:y1, x0:x1])
