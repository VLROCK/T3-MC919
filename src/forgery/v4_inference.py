"""V4 full inference: typed panels, lanes, SSL retrieval, matching and instances."""
from __future__ import annotations
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from .cli import file_hash
from .detectors_v3 import LayoutPredictor, offline_settings, domain_proxy
from . import matching_v3 as base
from .matching import rootsift
from .v3_artifacts import read_json
from .v4_common import DOMAINS, VARIANTS, runtime_assets
from .v4_learning import build_embedder, normalized_tensor, verify_model
from .v4_matching import (region_candidates, retrieve, baseline_records, verify_pair,
                          dense_lane_hypothesis, instance_masks)


class Layout:
    def __init__(self, cfg, parent_v3, selection, models, device):
        YOLO = offline_settings(); self.cfg = cfg; self.device = '0' if str(device).startswith('cuda') else device
        self.parent = LayoutPredictor(Path(parent_v3) / 'detectors/panel', Path(parent_v3) / 'detectors/text',
                                      selection['source_config'], self.device)
        self.panel = YOLO(str(verify_model(Path(models) / 'panel')))
        self.lane = YOLO(str(verify_model(Path(models) / 'lane')))

    def boxes(self, model, image, confidence):
        result = model.predict(source=cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
            imgsz=self.cfg['detectors']['image_size'], conf=confidence, iou=.5,
            max_det=200, device=self.device, verbose=False, save=False)[0].boxes
        h, w = image.shape[:2]
        for xy, cls, score in zip(result.xyxy.cpu().numpy(), result.cls.cpu().numpy(), result.conf.cpu().numpy()):
            box = [max(0, int(np.floor(xy[0]))), max(0, int(np.floor(xy[1]))),
                   min(w, int(np.ceil(xy[2]))), min(h, int(np.ceil(xy[3])))]
            if box[2] > box[0] and box[3] > box[1]: yield box, int(cls), float(score)

    def __call__(self, image):
        old = self.parent(image); typed, graphs = [], list(old['graphs']); dc = self.cfg['detectors']
        detections = sorted(self.boxes(self.panel, image, dc['confidence']), key=lambda item: -item[2])
        for box, cls, score in detections:
            if cls < 0 or cls >= len(DOMAINS): raise ValueError('Wrong V4 domain detector class count.')
            domain = DOMAINS[cls]
            if domain == 'graph':
                if score >= dc['graph_confidence']: graphs.append(box)
                continue
            if any(base.iomin(np.asarray(box), np.asarray(r['box'])) > .85 for r in typed): continue
            typed.append({'box': box, 'domain': domain, 'confidence': score, 'domain_labels': 'weak/procedural'})
            if len(typed) >= dc['max_panels']: break
        if not typed:
            h, w = image.shape[:2]
            typed = [{'box': box, 'domain': 'unknown', 'confidence': 0., 'domain_labels': 'fallback'}
                     for box in old['panels'] or [[0, 0, w, h]]]
        lanes = []
        for index, panel in enumerate(typed):
            x0, y0, x1, y1 = panel['box']; crop = image[y0:y1, x0:x1]
            if panel['domain'] != 'blot' and domain_proxy(crop) != 'gray_strip': continue
            for count, (box, _, score) in enumerate(self.boxes(self.lane, crop, dc['lane_confidence'])):
                if count >= dc['max_lanes_per_panel']: break
                a, b, c, d = box
                lanes.append({'box': [a + x0, b + y0, c + x0, d + y0], 'panel': index, 'confidence': score})
        return old, {'panels': [r['box'] for r in typed], 'graphs': graphs, 'text': old['text'],
                     'typed_panels': typed, 'lanes': lanes, 'domain_proxies': old['domain_proxies']}


def load_matcher(path, sift, device):
    import torch
    from lightglue import LightGlue
    model = LightGlue(features=None, input_dim=128, add_scale_ori=sift, weights=None,
                      flash=str(device).startswith('cuda'))
    state = torch.load(path, map_location='cpu', weights_only=True)
    for i in range(model.conf.n_layers):
        for old, new in ((f'self_attn.{i}', f'transformers.{i}.self_attn'), (f'cross_attn.{i}', f'transformers.{i}.cross_attn')):
            state = {k.replace(old, new): v for k, v in state.items()}
    if 'confidence_thresholds' not in state: state['confidence_thresholds'] = model.confidence_thresholds.detach().clone()
    model.load_state_dict(state, strict=True)
    return model.eval().to(device)


class PairMatcher:
    def __init__(self, assets, cfg, device):
        import torch
        from lightglue import ALIKED
        assets = Path(assets); self.cfg = cfg; self.device = device
        self.models = {'sift': load_matcher(assets / 'sift_lightglue.pth', True, device),
                       'aliked': load_matcher(assets / 'aliked_lightglue.pth', False, device)}
        def local_weight(url, *args, **kwargs):
            if not url.endswith('/aliked-n16.pth'): raise ValueError(f'Unexpected ALIKED asset request: {url}')
            return torch.load(assets / 'aliked-n16.pth', map_location='cpu', weights_only=True)
        # Upstream ALIKED always calls its download helper. Replace that call
        # only during construction, supplying the explicitly prefetched asset.
        with patch('torch.hub.load_state_dict_from_url', side_effect=local_weight):
            self.aliked = ALIKED(max_num_keypoints=cfg['max_features']).eval().to(device)

    def features(self, image, valid, aliked=False):
        import torch
        h, w = image.shape[:2]; scale = min(4., self.cfg['feature_side'] / max(h, w))
        width, height = max(16, round(w * scale)), max(16, round(h * scale))
        work = cv2.resize(image, (width, height), interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)
        factors = np.array([width / w, height / h], np.float32)
        if aliked:
            tensor = torch.from_numpy(np.ascontiguousarray(work.transpose(2, 0, 1))).float().to(self.device) / 255
            with torch.inference_mode(): features = self.aliked.extract(tensor, resize=None)
            features['keypoints'] = features['keypoints'] / torch.tensor(factors, device=self.device)
            xy = features['keypoints'][0].cpu().numpy()
        else:
            keypoints, desc = cv2.SIFT_create(nfeatures=self.cfg['max_features'], contrastThreshold=.001).detectAndCompute(
                cv2.cvtColor(work, cv2.COLOR_RGB2GRAY), None)
            if desc is None: keypoints, desc = [], np.empty((0, 128), np.float32)
            order = sorted(range(len(keypoints)), key=lambda i: (-keypoints[i].response, keypoints[i].pt))[:self.cfg['max_features']]
            keypoints, desc = [keypoints[i] for i in order], desc[order]
            xy = np.asarray([k.pt for k in keypoints], np.float32).reshape(-1, 2) / factors
            features = {'keypoints': torch.from_numpy(xy)[None].to(self.device),
                'descriptors': torch.from_numpy(rootsift(desc))[None].to(self.device),
                'scales': torch.tensor([[k.size / 2 / max(factors) for k in keypoints]], device=self.device),
                'oris': torch.tensor([[k.angle * np.pi / 180 for k in keypoints]], device=self.device)}
        ix = np.clip(np.rint(xy[:, 0]).astype(int), 0, w - 1)
        iy = np.clip(np.rint(xy[:, 1]).astype(int), 0, h - 1); keep = torch.from_numpy(valid[iy, ix]).to(self.device)
        for key in ('keypoints', 'descriptors', 'scales', 'oris', 'keypoint_scores'):
            if key in features: features[key] = features[key][:, keep]
        features['image_size'] = torch.tensor([[w, h]], dtype=torch.float32, device=self.device)
        return features

    def __call__(self, first, second, family):
        import torch
        if min(first['keypoints'].shape[1], second['keypoints'].shape[1]) < 4:
            return np.empty((0, 2), np.float32), np.empty((0, 2), np.float32)
        with torch.inference_mode(): prediction = self.models[family]({'image0': first, 'image1': second})
        pairs = prediction['matches'][0]
        return first['keypoints'][0, pairs[:, 0]].cpu().numpy(), second['keypoints'][0, pairs[:, 1]].cpu().numpy()


class Predictor:
    """Only RGB enters __call__; labels/GT are used exclusively by the evaluator."""
    def __init__(self, cfg, parent_v3, selection, models, assets, device='cuda'):
        import torch
        self.cfg, self.selection, self.device = cfg, selection, device
        runtime_assets(assets); self.geometry = dict(selection['effective_matching'])
        self.layout = Layout(cfg, parent_v3, selection, models, device)
        self.embedders = {}; self.models = Path(models)
        for domain in ('visual', 'blot'):
            path = verify_model(Path(models) / ('embedding_' + domain))
            state = torch.load(path, map_location='cpu', weights_only=False)
            if state['signature']['config'] != cfg or state['domain'] != domain: raise ValueError('Embedding/config/domain mismatch.')
            model = build_embedder(state['dimension']); model.load_state_dict(state['state_dict'], strict=True)
            self.embedders[domain] = model.eval().to(device)
        self.matcher = PairMatcher(assets, cfg['pair_matching'], device)

    def embed(self, image, regions):
        import torch
        from torch.nn.functional import normalize
        vectors = np.zeros((len(regions), self.cfg['embedding']['dimension']), np.float32)
        for domain in ('blot', 'visual'):
            indices = [i for i, r in enumerate(regions) if ('blot' if r['domain'] == 'blot' else 'visual') == domain]
            with torch.inference_mode():
                for start in range(0, len(indices), 16):
                    chunk = indices[start:start + 16]; batch = []
                    for i in chunk:
                        x0, y0, x1, y1 = regions[i]['box']
                        batch.append(normalized_tensor(image[y0:y1, x0:x1], self.cfg['embedding']['size']))
                    values = normalize(self.embedders[domain](torch.stack(batch).to(self.device)).float(), dim=-1)
                    vectors[chunk] = values.cpu().numpy()
        return vectors

    def __call__(self, image, variant=None):
        old_layout, layout = self.layout(image)
        records, baseline_info = baseline_records(image, old_layout, self.geometry)
        original, _ = base.masks_from_clusters(records, image.shape[:2], old_layout, self.geometry)
        if variant == 'v31_control': return original, {'variant': variant, 'baseline': baseline_info}
        if variant == 'v4_no_retrieval':
            masks, info = instance_masks(image, records, old_layout, layout, self.geometry, self.cfg['refinement'])
            return masks, {'variant': variant, 'baseline': baseline_info, 'postprocess': info}
        regions = region_candidates(image, layout, self.cfg)
        pairs = retrieve(regions, self.embed(image, regions), self.cfg['retrieval'])
        allowed = base.valid_mask(layout, image.shape[:2]); cache = {}; extra = []; events = []
        def feature(index, mirrored):
            key = (index, mirrored)
            if key not in cache:
                r = regions[index]; x0, y0, x1, y1 = r['box']
                crop, valid = image[y0:y1, x0:x1], allowed[y0:y1, x0:x1]
                if mirrored: crop, valid = np.fliplr(crop).copy(), np.fliplr(valid).copy()
                cache[key] = self.matcher.features(crop, valid, r['domain'] == 'blot')
            return cache[key]
        for i, j, similarity in pairs:
            first, second = regions[i], regions[j]; blot = first['domain'] == 'blot'
            phase = 'lane_blot' if first['kind'] == 'lane' else ('pair_blot' if blot else 'pair_visual')
            accepted = 0
            for mirror in ((False, True) if self.cfg['pair_matching']['mirror'] else (False,)):
                a, b = self.matcher(feature(i, False), feature(j, mirror), 'aliked' if blot else 'sift')
                if mirror: b[:, 0] = second['box'][2] - second['box'][0] - 1 - b[:, 0]
                a += np.array(first['box'][:2], np.float32); b += np.array(second['box'][:2], np.float32)
                record = verify_pair(a, b, image.shape[:2], self.cfg['pair_matching'], 'blot' if blot else 'visual', phase)
                if record is not None: extra.append(record); accepted += 1
            if not accepted and first['kind'] == 'lane':
                record = dense_lane_hypothesis(image, first, second, similarity, self.cfg)
                if record is not None: extra.append(record); accepted += 1
            events.append({'first': i, 'second': j, 'similarity': similarity, 'phase': phase, 'accepted': accepted})
        # Confidence-ranked retrieval establishes the order of extra hypotheses.
        extra = extra[:self.geometry['max_records']]
        info = {'n_regions': len(regions), 'n_pairs': len(pairs), 'baseline_records': len(records),
                'new_records': len(extra), 'n_lanes': len(layout['lanes']), 'pairs': events,
                'typed_panels': layout['typed_panels'], 'baseline': baseline_info,
                'raw_RGB_only': True}
        if variant is not None:
            if variant not in VARIANTS: raise ValueError('Unknown V4 variant.')
            active = records + [r for r in extra if variant != 'v4_no_lanes' or not r.phase.startswith('lane')]
            masks, post = instance_masks(image, active, old_layout, layout, self.geometry, self.cfg['refinement'],
                                         refine=variant != 'v4_no_refine')
            return masks, {**info, 'postprocess': post}
        refinement_cache = {}
        branches = {
            'v31_control': original,
            'v4_no_retrieval': instance_masks(image, records, old_layout, layout, self.geometry, self.cfg['refinement'], cache=refinement_cache)[0],
            'v4_no_lanes': instance_masks(image, records + [r for r in extra if not r.phase.startswith('lane')], old_layout,
                                          layout, self.geometry, self.cfg['refinement'], cache=refinement_cache)[0],
            'v4_no_refine': instance_masks(image, records + extra, old_layout, layout, self.geometry,
                                           self.cfg['refinement'], refine=False)[0],
            'v4_full': instance_masks(image, records + extra, old_layout, layout, self.geometry, self.cfg['refinement'], cache=refinement_cache)[0]}
        return branches, info
