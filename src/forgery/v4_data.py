"""Train-only panel corpus and procedural blot/lanes; semantic labels stay weak."""
from __future__ import annotations
import csv
import html
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import yaml

from .cli import file_hash
from .data import load_rgb, resolve_path, verify_manifest_files
from .detectors_v3 import graph_image, domain_proxy
from .v3_artifacts import digest, read_json
from .v4_common import DOMAINS, checked_frame, run_signature, seal, write
from .v4_io import jpeg as save_jpeg, text as atomic_text, yolo_sample


def weak_domain(image):
    """Bootstrap label, never a verified microscopy/macroscopy annotation."""
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    if min(h, w) < 24 or float(gray.std()) < 8: return 'unknown'
    proxy = domain_proxy(image)
    if proxy == 'gray_strip': return 'blot'
    color = np.ptp(image.astype(float), axis=2).mean()
    if proxy == 'repetitive' and color > 30: return 'macroscopy'
    # Broad residual pseudo class, deliberately recorded as weak.
    return 'microscopy' if max(h, w) / min(h, w) < 3 else 'unknown'


def synthetic_blot(rng, width=512, height=256):
    """Known lane boxes, variable bands/background, plus legitimate repeated shapes."""
    yy, xx = np.mgrid[:height, :width]
    gray = rng.uniform(195, 245) + rng.normal(0, 3, (height, width))
    gray += rng.uniform(-20, 20) * xx / width + rng.uniform(-10, 10) * yy / height
    count = int(rng.integers(4, 10)); lanes = []; gap = width / (count + 1)
    for i in range(count):
        center = gap * (i + 1) + rng.uniform(-.10, .10) * gap
        half = gap * rng.uniform(.16, .28)
        top, bottom = height * .12, height * .88
        for y in np.linspace(top + 10, bottom - 10, int(rng.integers(1, 5))):
            y += rng.uniform(-height * .08, height * .08)
            sx, sy = half * rng.uniform(.7, 1.1), rng.uniform(2, 6)
            gray -= rng.uniform(30, 170) * np.exp(-((xx - center) / sx) ** 4 - ((yy - y) / sy) ** 2)
        lanes.append([max(0, int(center - half - 3)), int(top),
                      min(width, int(center + half + 4)), int(bottom)])
    gray = np.clip(gray, 0, 255).astype(np.uint8)
    rgb = np.repeat(gray[..., None], 3, axis=2)
    if rng.random() < .2: rgb = 255 - rgb
    # These are lanes, not fraud labels: similar lanes are valid negatives too.
    return Image.fromarray(rgb), lanes


def corrupt_view(image, rng, cfg, size=None):
    """Views share >=36% of the original area; no GT/validation imagery involved."""
    size = int(size or cfg['size']); h, w = image.shape[:2]
    ch, cw = max(1, round(h * rng.uniform(.8, 1))), max(1, round(w * rng.uniform(.8, 1)))
    y, x = int(rng.integers(h - ch + 1)), int(rng.integers(w - cw + 1))
    im = image[y:y + ch, x:x + cw].copy()
    if rng.random() < .5: im = np.fliplr(im)
    if rng.random() < .5: im = np.flipud(im)
    im = np.rot90(im, int(rng.integers(4))).copy()
    im = cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)
    if rng.random() < .6:
        scale = rng.uniform(float(cfg['min_resolution']), 1)
        im = cv2.resize(cv2.resize(im, (max(8, round(size * scale)),) * 2,
                                  interpolation=cv2.INTER_AREA), (size, size), interpolation=cv2.INTER_CUBIC)
    if rng.random() < .7:
        quality = int(rng.integers(cfg['jpeg_quality'][0], cfg['jpeg_quality'][1] + 1))
        ok, encoded = cv2.imencode('.jpg', cv2.cvtColor(im, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok: raise RuntimeError('JPEG augmentation failed.')
        im = cv2.cvtColor(cv2.imdecode(encoded, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    if rng.random() < .25: im = cv2.GaussianBlur(im, (3, 3), rng.uniform(.3, 1.2))
    value = im.astype(np.float32) * rng.uniform(.75, 1.25) + rng.uniform(-15, 15)
    if rng.random() < .6: value += rng.normal(0, rng.uniform(0, cfg['max_noise_sigma']), value.shape)
    im = np.rint(np.clip(value, 0, 255)).astype(np.uint8)
    if rng.random() < .15: im = 255 - im
    if rng.random() < .25: im = np.repeat(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)[..., None], 3, 2)
    if rng.random() < .15:
        im = im.copy(); d = Image.fromarray(im); draw = ImageDraw.Draw(d)
        draw.text((int(rng.integers(size // 2)), int(rng.integers(size // 2))),
                  str(rng.choice(['A', 'B', '10 um', 'Control'])), fill='white'); im = np.array(d)
    return np.ascontiguousarray(im)


def review_page(corpus, output):
    records = [{'crop_id': str(r.crop_id), 'path': str(r.path), 'domain': str(r.domain),
                'synthetic': bool(r.synthetic)} for r in corpus.itertuples(index=False) if not r.synthetic]
    payload = json.dumps(records, ensure_ascii=False).replace('<', '\\u003c')
    template = '''<!doctype html><meta charset="utf-8"><title>Revisão opcional V4</title>
<style>body{font:15px sans-serif;margin:24px;background:#f5f5f5}#grid{display:grid;grid-template-columns:repeat(5,1fr);gap:12px}.card{background:white;padding:10px}img{width:100%;height:150px;object-fit:contain}button{padding:12px;margin:10px 0}select{width:100%}</style>
<h1>Revisão opcional dos recortes de treino</h1><p>Os nomes iniciais são rótulos fracos. Marque apenas os recortes revisados. Outros permanecem fracos. Não há imagens da validação ou do teste nesta página.</p>
<button id="save">Baixar reviewed_domains.csv</button><div id="grid"></div><script>
const rows=PAYLOAD, domains=DOMAINS;const grid=document.querySelector('#grid');
for(const row of rows){const c=document.createElement('div');c.className='card';const im=document.createElement('img');im.src=row.path;c.append(im);const p=document.createElement('p');p.textContent=row.crop_id;c.append(p);const s=document.createElement('select');for(const d of domains){const o=document.createElement('option');o.value=d;o.textContent=d;o.selected=d===row.domain;s.append(o)}s.onchange=()=>{row.domain=s.value;row.reviewed=true;check.checked=true};c.append(s);const label=document.createElement('label'),check=document.createElement('input');check.type='checkbox';check.onchange=()=>row.reviewed=check.checked;label.append(check,document.createTextNode(' Revisado'));c.append(label);grid.append(c)}
document.querySelector('#save').onclick=()=>{const content='crop_id,domain,reviewed\\n'+rows.filter(r=>r.reviewed).map(r=>[r.crop_id,r.domain,'true'].join(',')).join('\\n')+'\\n';const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([content],{type:'text/csv'}));a.download='reviewed_domains.csv';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)};</script>'''
    atomic_text(output / 'review.html', template.replace('PAYLOAD', payload).replace('DOMAINS', json.dumps(DOMAINS)), context='crop review HTML')


def verify_data(output):
    output = Path(output); complete = read_json(output / 'complete.json')
    if not complete['complete']: raise ValueError('Incomplete V4 preparation.')
    inventory = read_json(output / 'inventory.json')
    if file_hash(output / 'inventory.json') != complete['inventory_sha256']: raise ValueError('Changed data inventory.')
    for relative, expected in inventory.items():
        if file_hash(output / relative) != expected: raise ValueError(f'Changed prepared data: {relative}')
    corpus = pd.read_csv(output / 'corpus.csv', keep_default_na=False)
    groups = [set(corpus.loc[corpus.partition == p, 'group_id']) for p in ('train', 'val')]
    if groups[0] & groups[1]: raise ValueError('Inner source groups overlap.')
    return corpus


def prepare(data_root, manifest, cfg, output, annotations=None):
    from .matching_v2 import propose_regions_native
    output = Path(output)
    frame = checked_frame(manifest, 'train')
    verify_manifest_files(frame, data_root)
    frame = frame[frame.label == 0].sort_values('image_id').reset_index(drop=True)
    if frame.group_id.nunique() < 4: raise ValueError('Need >=4 authentic source groups.')
    signature = run_signature(cfg, train_manifest=file_hash(manifest),
                              annotations=file_hash(annotations) if annotations else None)
    seal(output, signature)
    if (output / 'complete.json').exists(): verify_data(output); return
    group_ids = np.array(sorted(frame.group_id.unique()), dtype=object)
    np.random.default_rng(cfg['seed']).shuffle(group_ids)
    val_groups = set(group_ids[:max(2, round(len(group_ids) * cfg['data']['inner_val_fraction']))])
    partitions = frame[~frame.group_id.isin(val_groups)].copy(), frame[frame.group_id.isin(val_groups)].copy()
    records = []
    for part, rows in zip(('train', 'val'), partitions):
        directory = output / 'crops' / part; directory.mkdir(parents=True, exist_ok=True)
        for count, row in enumerate(rows.itertuples(index=False)):
            image = load_rgb(resolve_path(data_root, row.image_path))
            boxes = propose_regions_native(image, {'max_panels': cfg['data']['max_source_panels']})
            boxes = boxes[1:] or boxes
            for index, box in enumerate(boxes[:cfg['data']['max_source_panels']]):
                x0, y0, x1, y1 = box
                if min(x1 - x0, y1 - y0) < 24: continue
                crop = image[y0:y1, x0:x1]; domain = weak_domain(crop)
                crop_id = digest([str(row.image_id), index])[:24]
                path = directory / (crop_id + '.jpg'); im = Image.fromarray(crop)
                im.thumbnail((cfg['data']['crop_side'],) * 2)
                save_jpeg(im, path, quality=97, context=f'corpus {part}: image_id={row.image_id} crop={index}')
                records.append(dict(crop_id=crop_id, path=path.relative_to(output).as_posix(),
                    image_id=row.image_id, group_id=row.group_id, partition=part, domain=domain,
                    x0=x0, y0=y0, x1=x1, y1=y1, synthetic=False, label_source='visual_proxy_unverified'))
            if (count + 1) % 100 == 0: print(f'V4 corpus {part}: {count + 1}/{len(rows)}', flush=True)
        synthetic_count = cfg['data']['synthetic_blots'] if part == 'train' else max(16, cfg['data']['synthetic_blots'] // 10)
        for i in range(synthetic_count):
            rng = np.random.default_rng(np.random.SeedSequence([cfg['seed'], part == 'val', i, 314]))
            image, _ = synthetic_blot(rng, int(rng.integers(256, 1025)), int(rng.integers(64, 385)))
            crop_id = f'synthetic_blot_{part}_{i:06d}'
            path = directory / (crop_id + '.jpg')
            save_jpeg(image, path, quality=97, context=crop_id)
            records.append(dict(crop_id=crop_id, path=path.relative_to(output).as_posix(),
                image_id=crop_id, group_id=crop_id, partition=part, domain='blot',
                x0=0, y0=0, x1=image.width, y1=image.height, synthetic=True, label_source='procedural_known'))
    corpus = pd.DataFrame(records)
    if annotations:
        reviewed = pd.read_csv(annotations, keep_default_na=False)
        if reviewed.crop_id.duplicated().any() or not set(reviewed.crop_id) <= set(corpus.crop_id):
            raise ValueError('Unknown/duplicate reviewed crop IDs; use the review page of this canonical corpus.')
        if not set(reviewed.domain) <= set(DOMAINS): raise ValueError('Unknown reviewed modality.')
        if not reviewed.reviewed.astype(str).str.lower().eq('true').all(): raise ValueError('Accept reviewed rows only.')
        changes = reviewed.set_index('crop_id').domain
        mask = corpus.crop_id.isin(changes.index)
        corpus.loc[mask, 'domain'] = corpus.loc[mask, 'crop_id'].map(changes)
        corpus.loc[mask, 'label_source'] = 'human_reviewed_crop'
    atomic_text(output / 'corpus.csv', corpus.to_csv(index=False, lineterminator='\n'), context='source crop manifest')
    review_page(corpus, output)
    for task in ('panel', 'lane'):
        for part in ('train', 'val'):
            pool = corpus[corpus.partition == part].reset_index(drop=True)
            counts = cfg['detectors'][f'{task}_{part}_images']
            for i in range(counts):
                rng = np.random.default_rng(np.random.SeedSequence([cfg['seed'], task == 'lane', part == 'val', i]))
                size = cfg['detectors']['image_size']; canvas = Image.new('RGB', (size, size), 'white')
                boxes, labels = [], []
                if task == 'lane':
                    tile, lanes = synthetic_blot(rng, int(rng.integers(280, 1201)), int(rng.integers(64, 385)))
                    scale = min((size - 64) / tile.width, (size - 64) / tile.height)
                    tw, th = round(tile.width * scale), round(tile.height * scale)
                    x, y = int(rng.integers(size - tw + 1)), int(rng.integers(size - th + 1))
                    tile = tile.resize((tw, th), Image.Resampling.BICUBIC); canvas.paste(tile, (x, y))
                    boxes = [[int(x + b[0] * scale), int(y + b[1] * scale),
                              min(size, int(x + b[2] * scale)), min(size, int(y + b[3] * scale))] for b in lanes]
                    labels = [0] * len(boxes)
                    # True negative lane-detector images from real non-blot crops.
                    if rng.random() < .20:
                        negatives = pool[pool.domain != 'blot']
                        if len(negatives):
                            tile = Image.open(output / negatives.iloc[int(rng.integers(len(negatives)))].path).convert('RGB')
                            tile.thumbnail((size, size)); canvas = Image.new('RGB', (size, size), 'white'); canvas.paste(tile, (0, 0))
                            boxes, labels = [], []
                else:
                    nr, nc = int(rng.integers(1, 4)), int(rng.integers(1, 4)); gap = 16
                    cw, ch = (size - (nc + 1) * gap) // nc, (size - (nr + 1) * gap) // nr
                    for iy in range(nr):
                        for ix in range(nc):
                            if rng.random() < .2: tile, domain = graph_image(rng, cw, ch), 'graph'
                            else:
                                item = pool.iloc[int(rng.integers(len(pool)))]; domain = item.domain
                                tile = Image.open(output / item.path).convert('RGB')
                            tile.thumbnail((cw, ch)); x = gap + ix * (cw + gap); y = gap + iy * (ch + gap)
                            canvas.paste(tile, (x, y)); boxes.append([x, y, x + tile.width, y + tile.height]); labels.append(DOMAINS.index(domain))
                yolo_sample(canvas, boxes, labels, output / task, part, i)
                if (i + 1) % 200 == 0: print(f'V4 {task}/{part}: {i + 1}/{counts}', flush=True)
        atomic_text(output / task / 'dataset.yaml', yaml.safe_dump({'path': str((output / task).resolve()),
            'train': 'images/train', 'val': 'images/val', 'names': dict(enumerate(DOMAINS)) if task == 'panel' else {0: 'lane'}}), context=f'{task} data YAML')
    inventory = {p.relative_to(output).as_posix(): file_hash(p) for p in sorted(output.rglob('*'))
                 if p.is_file() and p.name not in {'signature.json', 'inventory.json', 'complete.json'} and not p.name.startswith('.v4-')}
    write(output / 'inventory.json', inventory)
    write(output / 'complete.json', {'complete': True, 'inventory_sha256': file_hash(output / 'inventory.json'),
        'source_train_manifest_sha256': file_hash(manifest), 'n_crops': len(corpus),
        'domain_counts': corpus.domain.value_counts().to_dict(), 'label_sources': corpus.label_source.value_counts().to_dict(),
        'scope': 'authentic canonical train + procedural data; optional human crop review; inner groups disjoint',
        'semantic_labels_verified': bool((corpus.label_source == 'human_reviewed_crop').all()),
        'preparation_io': 'fresh temporary inode, fsync, byte read-back, atomic replace; max 3 attempts'})
    verify_data(output)
