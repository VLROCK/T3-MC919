"""Compare frozen generic/LeJEPA descriptors on GT-induced native panel pairs.

Exploratory retrieval only, not forgery classification or mask localization.
The top-k shortlist uses embeddings only; annotations evaluate it afterwards.
"""
from __future__ import annotations
import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from forgery.cli import file_hash, read_config, write_json
from forgery.data import load_manifest, load_rgb, load_instance_masks, resolve_path, verify_manifest_files
from forgery.matching_v2 import propose_regions_native


def pair_targets(regions, masks, fraction=.05, min_pixels=16):
    """Pairs of proposed panels sharing >=5% and >=16 pixels of one GT instance."""
    pairs = set()
    for mask in masks:
        minimum = max(min_pixels, int(np.ceil(mask.sum()*fraction)))
        inside = [i for i,(x0,y0,x1,y1) in enumerate(regions)
                  if np.count_nonzero(mask[y0:y1,x0:x1]) >= minimum]
        pairs.update((a,b) for a in inside for b in inside if a < b)
    return pairs


def rank_queries(vectors, pairs):
    vectors = np.asarray(vectors, dtype=np.float64)
    similarity = vectors@vectors.T
    np.fill_diagonal(similarity, -np.inf)
    rows=[]
    for source in sorted({x for pair in pairs for x in pair}):
        targets = {b if a==source else a for a,b in pairs if source in (a,b)}
        # Fixed stable tie handling, no GT-based reranking.
        ranking = np.argsort(-similarity[source], kind='stable')
        ranking = [int(x) for x in ranking if x != source]
        rows.append({'source_panel':source,'n_targets':len(targets),
                     'recall_at_1':len(targets & set(ranking[:1]))/len(targets),
                     'recall_at_4':len(targets & set(ranking[:4]))/len(targets),
                     'hit_at_1':bool(targets & set(ranking[:1])),
                     'hit_at_4':bool(targets & set(ranking[:4])),
                     'ranked_panels':ranking,'positive_panels':sorted(targets)})
    return rows


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--split-dir',type=Path,default=Path('splits'))
    p.add_argument('--generic',type=Path,default=Path('.cache/lejepa/resnet18_imagenet.pt'))
    p.add_argument('--adapted',type=Path,default=Path('outputs/lejepa_v1_retry1/best.pt'))
    p.add_argument('--config',type=Path,default=Path('configs/pipeline_v2_db.yaml'))
    p.add_argument('--output',type=Path,default=Path('outputs/mask_study_v1/panel_retrieval'))
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--max-cases',type=int,default=64)
    args=p.parse_args(argv)
    if not 2 <= args.max_cases <= 64: raise ValueError('Bounded pilot: 2..64 cases.')
    if args.output.exists() and any(args.output.iterdir()): raise FileExistsError(args.output)
    from forgery.mask_study import source_signature
    from forgery.ssl_lejepa import FrozenLeJEPAEncoder
    import torch
    torch.set_num_threads(2)
    # Both initial and adapted weights are explicit and match training provenance.
    original=torch.load(args.generic,map_location='cpu',weights_only=True)
    adapted=torch.load(args.adapted,map_location='cpu',weights_only=True)
    train_hash=file_hash(args.split_dir/'train.csv')
    if (original.get('kind')!='generic_resnet18_imagenet' or adapted.get('kind')!='lejepa_encoder'
            or adapted.get('selection',{}).get('initial_weights_sha256')!=file_hash(args.generic)
            or adapted.get('selection',{}).get('train_csv_sha256')!=train_hash):
        raise ValueError('Encoder pair/training provenance mismatch.')
    frame=load_manifest(args.split_dir/'val.csv')
    if set(frame.split.astype(str))!={'val'}: raise ValueError('Canonical validation only.')
    inventory=load_manifest(args.split_dir/'manifest.csv')
    pd.testing.assert_frame_equal(frame.sort_values('image_id').reset_index(drop=True),
        inventory[inventory.split=='val'].sort_values('image_id').reset_index(drop=True),check_dtype=False)
    frame=frame[frame.label==1].drop_duplicates('group_id').copy()
    frame['order']=frame.image_id.map(lambda x:hashlib.sha256(('panel-pair42:'+str(x)).encode()).hexdigest())
    frame=frame.sort_values('order').head(args.max_cases).drop(columns='order')
    verify_manifest_files(frame,args.data_root)
    args.output.mkdir(parents=True)
    frame.to_csv(args.output/'sources.csv',index=False)
    config=read_config(args.config)
    prepared=[]; coverage=[]
    for row in frame.itertuples(index=False):
        image=load_rgb(resolve_path(args.data_root,row.image_path))
        boxes=propose_regions_native(image,config)[1:]
        masks=load_instance_masks(resolve_path(args.data_root,row.mask_path),row.height,row.width)
        targets=pair_targets(boxes,masks)
        coverage.append({'image_id':row.image_id,'n_panels':len(boxes),'n_positive_pairs':len(targets)})
        if targets: prepared.append((row,image,boxes,targets))
    pd.DataFrame(coverage).to_csv(args.output/'pair_coverage.csv',index=False)
    results=[]; summary={}
    for name,path in [('generic_imagenet',args.generic),('lejepa_adapted',args.adapted)]:
        encoder=FrozenLeJEPAEncoder(path,device=args.device)
        method_rows=[]
        for row,image,boxes,targets in prepared:
            vectors=np.stack([encoder.encode(image[y0:y1,x0:x1]) for x0,y0,x1,y1 in boxes])
            for item in rank_queries(vectors,targets):
                method_rows.append({'method':name,'image_id':row.image_id,'group_id':row.group_id,**item})
        df=pd.DataFrame(method_rows)
        summary[name]={'eligible_figures':len(prepared),'n_queries':len(df),
                       **{k:float(df[k].mean()) if len(df) else None
                          for k in ['recall_at_1','recall_at_4','hit_at_1','hit_at_4']}}
        results.extend(method_rows)
        del encoder
        if args.device=='cuda':torch.cuda.empty_cache()
    pd.DataFrame(results).to_csv(args.output/'per_query.csv',index=False)
    write_json(args.output/'summary.json',{'purpose':'GT-induced_panel_pair_retrieval_proxy_only',
        'n_sampled_figures':len(frame),'n_eligible_figures':len(prepared),'results':summary,
        'generic_sha256':file_hash(args.generic),'adapted_sha256':file_hash(args.adapted),
        'manifest_sha256':file_hash(args.split_dir/'val.csv'),'source_sha256':file_hash(__file__),
        'layout_source_hashes':source_signature(),'local_test_opened':False,'selection_allowed':False,
        'layout_source_sha256':file_hash(ROOT/'src/forgery/matching_v2.py'),
        'encoder_source_sha256':file_hash(ROOT/'src/forgery/ssl_lejepa.py'),
        'thresholds':{'GT_fraction':.05,'GT_pixels':16,'top_k':[1,4]},
        'caveat':'Proposal-dependent cross-panel subset; excludes within-panel copies. No detection or segmentation S, and no model selection.'})
    print(summary)


if __name__=='__main__':main()
