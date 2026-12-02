"""Two domain-specific self-supervised retrieval encoders and YOLO training."""
from __future__ import annotations
import math
from pathlib import Path
import time

import numpy as np
import pandas as pd

from .cli import file_hash
from .data import load_rgb
from .detectors_v3 import offline_settings
from .v3_artifacts import read_json
from .v4_common import run_signature, runtime_assets, save_torch, seal, seed_all, write
from .v4_data import corrupt_view, verify_data


def build_embedder(dimension=256, initialization=None):
    import torch
    from torch import nn
    from torchvision.models import resnet34
    backbone = resnet34(weights=None)
    if initialization:
        backbone.load_state_dict(torch.load(initialization, map_location='cpu', weights_only=True), strict=True)
    backbone.fc = nn.Identity()
    return nn.Sequential(backbone, nn.Linear(512, 512), nn.LayerNorm(512), nn.GELU(), nn.Linear(512, dimension))


def contrastive_loss(features, identities, groups, temperature=.08):
    """SupCon-style multi-view loss; different crops of a case are not false negatives."""
    import torch
    from torch.nn.functional import normalize
    features = normalize(features.float(), dim=-1)
    logits = features @ features.T / temperature
    diagonal = torch.eye(len(features), dtype=torch.bool, device=features.device)
    positives = (identities[:, None] == identities[None, :]) & ~diagonal
    denominator = ((groups[:, None] != groups[None, :]) | positives) & ~diagonal
    if not positives.any(dim=1).all(): raise ValueError('Every anchor needs another view of the same crop.')
    log_probability = logits - torch.logsumexp(logits.masked_fill(~denominator, -torch.inf), dim=1, keepdim=True)
    return -(log_probability.masked_fill(~positives, 0).sum(1) / positives.sum(1)).mean()


def normalized_tensor(image, size):
    import cv2
    import torch
    value = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    value = (value - np.array([.485, .456, .406], np.float32)) / np.array([.229, .224, .225], np.float32)
    return torch.from_numpy(np.ascontiguousarray(value.transpose(2, 0, 1)))


class Views:
    def __init__(self, frame, directory, cfg, seed):
        self.frame = frame.reset_index(drop=True); self.directory = Path(directory); self.cfg = cfg; self.seed = seed; self.epoch = 0
        self.groups = pd.Categorical(self.frame.group_id).codes

    def __len__(self): return len(self.frame)

    def __getitem__(self, index):
        import torch
        row = self.frame.iloc[index]; image = load_rgb(self.directory / row.path)
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, int(index)]))
        views = [normalized_tensor(corrupt_view(image, rng, self.cfg), self.cfg['size']) for _ in range(2)]
        return torch.stack(views), int(index), int(self.groups[index])


def worker_threads(_):
    import cv2
    import torch
    cv2.setNumThreads(1); torch.set_num_threads(1)


def retrieval_score(model, dataset, device, limit=512, with_loss=False):
    import torch
    from torch.nn.functional import normalize
    model.eval(); embeddings = []; groups = []; identities = []
    # Fixed, group-diverse validation order; training never reads these crops.
    by_group = {}
    for i in sorted(range(len(dataset)), key=lambda i: str(dataset.frame.iloc[i].crop_id)):
        by_group.setdefault(int(dataset.groups[i]), []).append(i)
    order = [items[offset] for offset in range(max(map(len, by_group.values())))
             for _, items in sorted(by_group.items()) if offset < len(items)][:limit]
    with torch.inference_mode():
        for start in range(0, len(order), 16):
            samples = [dataset[i] for i in order[start:start + 16]]
            batch = torch.cat([s[0] for s in samples]).to(device)
            embeddings.append(normalize(model(batch).float(), dim=-1).cpu())
            identities.extend([s[1] for s in samples for _ in range(2)])
            groups.extend([s[2] for s in samples for _ in range(2)])
    z = torch.cat(embeddings); scores = z @ z.T
    ids, g = torch.tensor(identities), torch.tensor(groups)
    allowed = (g[:, None] != g[None, :]) | (ids[:, None] == ids[None, :])
    allowed.fill_diagonal_(False); scores.masked_fill_(~allowed, -torch.inf)
    score = float((ids[scores.argmax(1)] == ids).float().mean())
    loss = float(contrastive_loss(z, ids, g, dataset.cfg['temperature']))
    return (score, loss) if with_loss else score


def train_embedding(domain, cfg, data_directory, output, asset_directory, device='cuda'):
    import torch
    from torch.utils.data import DataLoader, WeightedRandomSampler
    data_directory, output, asset_directory = map(Path, (data_directory, output, asset_directory))
    corpus = verify_data(data_directory); runtime_assets(asset_directory)
    if domain not in ('blot', 'visual'): raise ValueError('Expected blot or visual encoder.')
    frame = corpus[corpus.domain.eq('blot') if domain == 'blot' else ~corpus.domain.isin(['blot', 'graph'])]
    train, val = [frame[frame.partition == part].reset_index(drop=True) for part in ('train', 'val')]
    if min(train.group_id.nunique(), val.group_id.nunique()) < 2: raise ValueError('Insufficient disjoint source groups for SSL.')
    signature = run_signature(cfg, domain=domain, data_sha256=file_hash(data_directory / 'complete.json'),
                              initialization_sha256=file_hash(asset_directory / 'resnet34.pt'))
    seal(output, signature)
    if (output / 'complete.json').exists(): return verify_model(output)
    seed_all(cfg['seed']); ecfg = cfg['embedding']
    train_data, val_data = Views(train, data_directory, ecfg, cfg['seed']), Views(val, data_directory, ecfg, cfg['seed'] + 991)
    model = build_embedder(ecfg['dimension'], asset_directory / 'resnet34.pt').to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=ecfg['learning_rate'], weight_decay=ecfg['weight_decay'])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda e:
        min(1., (e + 1) / 3) * (.05 + .95 * (1 + math.cos(math.pi * e / ecfg['epochs'])) / 2))
    start_epoch, best, best_loss, history = 0, -1., float('inf'), []
    last = output / 'last.pt'
    if last.exists():
        state = torch.load(last, map_location='cpu', weights_only=False)
        if state['signature'] != signature: raise ValueError('Stale SSL resume checkpoint.')
        model.load_state_dict(state['state_dict']); optimizer.load_state_dict(state['optimizer']); scheduler.load_state_dict(state['scheduler'])
        start_epoch, best, history = state['epoch'] + 1, state['best'], state['history']
        best_loss = state['best_loss']
        torch.set_rng_state(state['rng'])
        if torch.cuda.is_available() and state.get('cuda_rng') is not None: torch.cuda.set_rng_state_all(state['cuda_rng'])
    started = time.perf_counter()
    if not (output / 'initial_proxy.json').exists():
        score, loss = retrieval_score(model, val_data, device, ecfg['max_validation_crops'], with_loss=True)
        write(output / 'initial_proxy.json', {'inner_retrieval_top1': score, 'inner_contrastive_loss': loss,
                                             'scope': 'generic ImageNet initialization; not a forgery score'})
    # Real crops receive half the sampling mass when both real/procedural sources exist.
    weights = np.ones(len(train), dtype=float)
    if train.synthetic.any() and (~train.synthetic).any():
        weights = np.where(train.synthetic, .5 / train.synthetic.sum(), .5 / (~train.synthetic).sum())
    for epoch in range(start_epoch, ecfg['epochs']):
        train_data.epoch = epoch
        generator = torch.Generator().manual_seed(cfg['seed'] + epoch)
        sampler = WeightedRandomSampler(weights, ecfg['batch'] * ecfg['steps_per_epoch'], replacement=True, generator=generator)
        loader = DataLoader(train_data, batch_size=ecfg['batch'], sampler=sampler,
                            num_workers=ecfg['workers'], pin_memory=str(device).startswith('cuda'), drop_last=True,
                            worker_init_fn=worker_threads)
        model.train(); losses = []
        for views, identity, group in loader:
            views = views.flatten(0, 1).to(device, non_blocking=True)
            z = model(views)
            loss = contrastive_loss(z, identity.repeat_interleave(2).to(device), group.repeat_interleave(2).to(device), ecfg['temperature'])
            if not torch.isfinite(loss): raise FloatingPointError('Non-finite contrastive loss.')
            optimizer.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step(); losses.append(float(loss.detach()))
        score, val_loss = retrieval_score(model, val_data, device, ecfg['max_validation_crops'], with_loss=True)
        scheduler.step(); row = {'epoch': epoch + 1, 'loss': float(np.mean(losses)), 'inner_retrieval_top1': score,
                                 'inner_contrastive_loss': val_loss,
                                 'learning_rate': optimizer.param_groups[0]['lr']}; history.append(row)
        improved = score > best or (score == best and val_loss < best_loss)
        if improved: best, best_loss = score, val_loss
        checkpoint = {'signature': signature, 'state_dict': model.state_dict(), 'domain': domain,
                      'dimension': ecfg['dimension'], 'size': ecfg['size'], 'epoch': epoch, 'best': best, 'best_loss': best_loss,
                      'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(), 'history': history,
                      'rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}
        save_torch(last, checkpoint)
        if improved:
            save_torch(output / 'best.pt', {k: v for k, v in checkpoint.items() if k in
                ('signature', 'state_dict', 'domain', 'dimension', 'size', 'epoch', 'best')})
        pd.DataFrame(history).to_csv(output / 'history.csv', index=False)
        print(f'SSL {domain}: {row}', flush=True)
        if epoch + 1 < ecfg['epochs'] and time.perf_counter() - started > cfg['runtime']['training_budget_hours'] * 3600:
            raise TimeoutError('SSL budget reached at epoch boundary; rerun the same V4 chain to resume last.pt.')
    write(output / 'complete.json', {'complete': True, 'checkpoint_sha256': file_hash(output / 'best.pt'),
        'domain': domain, 'best_inner_retrieval': best, 'epochs_completed': len(history),
        'seconds_this_invocation': time.perf_counter() - started, 'train_groups': train.group_id.nunique(),
        'inner_val_groups': val.group_id.nunique(), 'training_scope': 'self-supervised train-only augmented overlap views',
        'metric_scope': 'retrieval proxy, not forgery segmentation or Kaggle score'})
    return verify_model(output)


def verify_model(output):
    output = Path(output); metadata = read_json(output / 'complete.json')
    if not metadata.get('complete') or file_hash(output / 'best.pt') != metadata['checkpoint_sha256']:
        raise ValueError(f'Incomplete/changed V4 model: {output}')
    return output / 'best.pt'


def train_detector(task, cfg, data_directory, output, asset_directory, device='0'):
    data_directory, output, asset_directory = map(Path, (data_directory, output, asset_directory))
    verify_data(data_directory); runtime_assets(asset_directory)
    signature = run_signature(cfg, task=task, data_sha256=file_hash(data_directory / 'complete.json'),
                              initialization_sha256=file_hash(asset_directory / cfg['detectors']['model']))
    seal(output, signature)
    if (output / 'complete.json').exists(): return verify_model(output)
    YOLO = offline_settings()
    resumable = output / 'resume.pt'
    import torch
    candidates = [p for p in (resumable, output / 'run/weights/last.pt') if p.exists()]
    last = max(candidates, key=lambda p: int(torch.load(p, map_location='cpu', weights_only=False).get('epoch', -1))) if candidates else output / 'run/weights/last.pt'
    resume = last.exists()
    if (output / 'run').exists() and not resume:
        raise ValueError('Partial YOLO directory without last.pt; preserve it and use another V4_OUT.')
    model = YOLO(str(last if resume else asset_directory / cfg['detectors']['model']))
    started = time.perf_counter(); budget = {'hit': False}
    def stop_at_budget(trainer):
        if time.perf_counter() - started > cfg['runtime']['training_budget_hours'] * 3600:
            budget['hit'] = True; trainer.stop = True
    model.add_callback('on_train_epoch_end', stop_at_budget)
    def retain_resume(trainer):
        # final_eval strips optimizer/epoch from last.pt and invokes this event
        # again. Capture the unstripped epoch checkpoint only once per epoch.
        import shutil
        if budget['hit'] and not budget.get('copied') and trainer.last.exists():
            shutil.copyfile(trainer.last, resumable); budget['copied'] = True
    model.add_callback('on_fit_epoch_end', retain_resume)
    def training_threads(_):
        import cv2
        import torch
        cv2.setNumThreads(1)
        torch.set_num_threads(max(1, cfg['runtime']['threads'] - cfg['detectors']['workers']))
    model.add_callback('on_train_start', training_threads)
    if resume:
        model.train(resume=True, device=device)
    else:
        dc = cfg['detectors']
        model.train(data=str((data_directory / task / 'dataset.yaml').resolve()), epochs=dc['epochs'],
            imgsz=dc['image_size'], batch=dc['batch'], workers=dc['workers'], device=device,
            optimizer='AdamW', lr0=dc['learning_rate'], lrf=.05, weight_decay=dc['weight_decay'],
            patience=dc['patience'], warmup_epochs=2, warmup_bias_lr=0., seed=cfg['seed'],
            amp=False, deterministic=True, cache=False, mosaic=.3, close_mosaic=5, mixup=0.,
            degrees=3., translate=.1, scale=.3, fliplr=.5, flipud=0., hsv_h=.01, hsv_s=.15, hsv_v=.25,
            project=str(output.resolve()), name='run', exist_ok=False, plots=False, verbose=False)
    history = pd.read_csv(output / 'run/results.csv')
    if budget['hit'] and len(history) < cfg['detectors']['epochs']:
        raise TimeoutError('YOLO budget reached; rerun the same chain to resume resume.pt.')
    import shutil
    shutil.copyfile(output / 'run/weights/best.pt', output / 'best.pt')
    write(output / 'complete.json', {'complete': True, 'task': task, 'checkpoint_sha256': file_hash(output / 'best.pt'),
        'epochs_completed': len(history), 'seconds_this_invocation': time.perf_counter() - started,
        'label_scope': 'procedural lane boxes / weak domain panel boxes; no certified real modality accuracy'})
    return verify_model(output)
