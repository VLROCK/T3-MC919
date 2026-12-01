"""Bounded forensic probe: matching without layout models, no model selection.

This is NOT a V3 rerun: own detector weights/layout caches remain on the cluster.
It compares candidate generation/fitting on explicitly requested validation rows.
Original production sources/configurations/checkpoints are never changed.
"""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='2'
import argparse
from pathlib import Path
import sys
import time
import cv2
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from forgery import matching_v3 as matching
from forgery.cli import write_json,file_hash
from forgery.data import load_manifest,load_rgb,resolve_path


def anchored_before_spatial(ids,dist,points,alpha,separation,limit):
    """Independently express the published source's ordering of the two tests."""
    edges=set()
    for i,(row,dd) in enumerate(zip(ids,dist)):
        eligible=[(int(j),float(d)) for j,d in zip(row,dd) if j>=0 and j!=i]
        if len(eligible)<2:continue
        anchor=eligible[0][1];cut=None
        for k,(_,d) in enumerate(eligible[1:],1):
            if d>max(anchor,1e-8)/alpha:cut=k;break
        if cut is None:continue
        for j,_ in eligible[:cut]:
            if np.linalg.norm(points[i]-points[j])>=separation:edges.add(tuple(sorted((i,j))))
    return np.array(sorted(edges)[:limit],np.int32).reshape(-1,2),len(edges)


def run(args):
    cv2.setNumThreads(2);frame=load_manifest(args.manifest)
    if set(frame.split)!={'val'}:raise ValueError('Probe accepts canonical validation only, never test.')
    cfg=matching.configuration();rows=[]
    def checkpoint(complete=False):
        write_json(args.output,{'scope':'Exploratory probe on selected validation failures; full image, no layout/text exclusion. Not full V3 scoring. Five-neighbor alternatives use the first five of the same 48-neighbor search results.',
            'opencv':cv2.__version__,'manifest_sha256':file_hash(args.manifest),'threads':2,
            'source_sha256':file_hash(Path(matching.__file__)),'observations':rows,'complete':complete,
            'weights_or_production_code_modified':False,'test_evaluated':False})
    for image_id in args.image_id:
        row=frame.set_index('image_id').loc[image_id];path=resolve_path(args.data_root,row.image_path)
        if file_hash(path)!=row.sha256:raise ValueError('Image bytes differ from frozen manifest.')
        image=load_rgb(path);start=time.perf_counter();points,descriptors,extraction=matching.extract_features(image,cfg)
        cv2.setRNGSeed(cfg['seed']);index=cv2.flann_Index(descriptors,dict(algorithm=1,trees=cfg['flann_trees']))
        ids=[];dist=[]
        for begin in range(0,len(points),cfg['query_batch']):
            i,d=index.knnSearch(descriptors[begin:begin+cfg['query_batch']],min(48,len(points)),params=dict(checks=cfg['flann_checks']))
            ids.append(i);dist.append(np.sqrt(np.maximum(d,0)))
        ids=np.concatenate(ids);dist=np.concatenate(dist);minimum=max(cfg['min_separation'],cfg['separation_fraction']*max(image.shape[:2]))
        for mode in ('current_48','current_5','anchor_before_spatial_5'):
            if mode.startswith('current'):
                k=48 if mode.endswith('48') else 5
                full,diag=matching.g2nn_from_neighbors(ids[:,:k],dist[:,:k],points,cfg['g2nn_alpha'],minimum,1_000_000)
                before=diag['n_matches_before_cap'];pairs=full[:cfg['max_matches']]
            else:
                pairs,before=anchored_before_spatial(ids[:,:5],dist[:,:5],points,cfg['g2nn_alpha'],minimum,cfg['max_matches'])
            calls=[];original=matching.estimate
            def spy(a,b,config):
                matrix,keep=original(a,b,config)
                calls.append({'n_input':len(a),'valid_transform':matrix is not None,
                    'n_inliers':int(keep.sum()) if keep is not None else 0,
                    'ratio':float(keep.mean()) if keep is not None else 0.,
                    'fails_ratio':bool(keep is not None and keep.mean()<cfg['min_inlier_ratio'])})
                return matrix,keep
            try:
                matching.estimate=spy;records,diag=matching.robust_clusters(points,pairs,image.shape[:2],{},cfg)
            finally:matching.estimate=original
            rows.append({'image_id':image_id,'mode':mode,'image_shape':list(image.shape[:2]),
                'extraction':extraction,'matches_before_cap':int(before),'matches_retained':len(pairs),
                'retained_endpoint_coverage':float(len(np.unique(pairs))/len(points)) if len(points) else 0.,
                'largest_lower_endpoint_index':int(pairs[:,0].max()) if len(pairs) else None,
                'first_global_fit':calls[0] if calls else None,'fits_failing_ratio':sum(c['fails_ratio'] for c in calls),
                'fits_attempted':len(calls),'n_records':len(records),
                'records_global':sum(r.phase=='global' for r in records),'records_local':sum(r.phase=='local' for r in records)})
            checkpoint()
            print(rows[-1],flush=True)
        print(f'{image_id}: {time.perf_counter()-start:.1f}s',flush=True)
    checkpoint(complete=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,required=True);p.add_argument('--manifest',type=Path,default=Path('splits/val.csv'))
    p.add_argument('--image-id',action='append',required=True)
    p.add_argument('--output',type=Path,default=Path('results/matching_v3/review/matching_probe.json'))
    run(p.parse_args())
