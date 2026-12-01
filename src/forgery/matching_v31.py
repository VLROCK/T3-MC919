"""Controlled G2NN repair; original V3 sources remain byte-for-byte intact.

k5_only: exactly the old candidate policy with five neighbors.
selective: anchor before spatial exclusion; quality/spatial candidate budget.
local_support: selective + global absolute support before spatial clustering,
               then a >=.20 inlier ratio on each independently refitted group.
The fourth reported variant disables instance merging on selective geometry.
"""
from __future__ import annotations
from collections import Counter,defaultdict
import math
import cv2
import numpy as np
from scipy.spatial import cKDTree
from sklearn.cluster import HDBSCAN
from . import matching_v3 as base
from .matching import local_inlier_ratio

POLICIES=('k5_only','selective','local_support')
VARIANTS=(*POLICIES,'selective_no_merge')


def configuration(config=None,source_config=None):
    raw=dict((config or {}).get('matching',config or {}))
    cfg={**base.configuration(source_config),'neighbors':5,**raw}
    cfg.setdefault('budget_grid',8)
    cfg.setdefault('global_min_inlier_ratio',0.)
    cfg.setdefault('local_min_inlier_ratio',.2)
    base.configuration(cfg)
    if int(cfg['neighbors'])!=5:raise ValueError('This fixed repair experiment requires five neighbors.')
    if not 1<=int(cfg['budget_grid'])<=32:raise ValueError('budget_grid must be in 1..32.')
    for key in ('global_min_inlier_ratio','local_min_inlier_ratio'):
        if not 0<=cfg[key]<=1:raise ValueError(f'{key} must be in [0,1].')
    return cfg


def neighbor_search(descriptors,cfg):
    if len(descriptors)<4:return np.empty((len(descriptors),0),np.int32),np.empty((len(descriptors),0),np.float32)
    cv2.setRNGSeed(int(cfg['seed']))
    index=cv2.flann_Index(np.ascontiguousarray(descriptors,np.float32),dict(algorithm=1,trees=int(cfg['flann_trees'])))
    ids=[];distances=[];batch=int(cfg['query_batch'])
    for start in range(0,len(descriptors),batch):
        ii,dd=index.knnSearch(descriptors[start:start+batch],min(5,len(descriptors)),params=dict(checks=int(cfg['flann_checks'])))
        ids.append(ii);distances.append(np.sqrt(np.maximum(dd,0)))
    return np.concatenate(ids),np.concatenate(distances)


def spatial_budget(edges,points,shape,maximum,grid):
    """Round-robin across unordered endpoint-cell pairs, quality within each.

    `edges` contains ((a,b), ratio_to_gap_witness, descriptor_distance). No GT,
    labels or feature response ranks enter selection. Exact descriptor ties use
    endpoint coordinates; numeric point IDs are only a final deterministic tie.
    """
    h,w=shape;buckets=defaultdict(list)
    for pair,ratio,distance in edges:
        a,b=pair
        def cell(p):return (min(grid-1,max(0,int(p[1]*grid/h))),min(grid-1,max(0,int(p[0]*grid/w))))
        key=tuple(sorted((cell(points[a]),cell(points[b]))))
        coordinate=tuple(sorted((tuple(map(float,points[a])),tuple(map(float,points[b])))))
        buckets[key].append((float(ratio),float(distance),coordinate,a,b))
    ranked=[]
    for key,rows in buckets.items():
        for rank,item in enumerate(sorted(rows)):
            ranked.append((rank,*item,key))
    chosen=sorted(ranked)[:int(maximum)]
    pairs=np.array([(item[4],item[5]) for item in chosen],np.int32).reshape(-1,2)
    return pairs,{'budget_cells':len(buckets),'n_matches_before_cap':len(edges),
                  'match_cap_reached':len(edges)>maximum,'candidate_budget':'quality_spatial_round_robin'}


def candidates(ids,distances,points,shape,cfg):
    minimum=max(cfg['min_separation'],cfg['separation_fraction']*max(shape))
    legacy,old=base.g2nn_from_neighbors(ids,distances,points,cfg['g2nn_alpha'],minimum,cfg['max_matches'])
    edges={};ambiguous=0;near=0;queries=0
    for i,(neighbors,ds) in enumerate(zip(ids,distances)):
        eligible=[(int(j),float(d)) for j,d in zip(neighbors,ds) if j>=0 and j!=i]
        if len(eligible)<2:continue
        queries+=1;anchor=eligible[0][1];cut=None
        for k,(_,distance) in enumerate(eligible[1:],1):
            if distance>max(anchor,1e-8)/cfg['g2nn_alpha']:cut=k;break
        if cut is None:ambiguous+=1;continue
        witness=max(eligible[cut][1],1e-8)
        for j,distance in eligible[:cut]:
            if np.linalg.norm(points[j]-points[i])<minimum:near+=1;continue
            pair=tuple(sorted((i,j)));quality=(distance/witness,distance)
            if pair not in edges or quality<edges[pair]:edges[pair]=quality
    selected,stats=spatial_budget([(pair,*quality) for pair,quality in edges.items()],points,shape,
                                  int(cfg['max_matches']),int(cfg['budget_grid']))
    return {'k5_only':legacy,'selective':selected,'local_support':selected}, {
        'k5_only':{**old,'candidate_budget':'legacy_index_order','n_matches':len(legacy)},
        'selective':{**stats,'n_matches':len(selected),'g2nn_queries':queries,
                     'ambiguous_queries':ambiguous,'near_pairs_rejected_after_gap':near}}


def robust_clusters(points,matches,shape,layout,cfg,policy):
    if policy not in POLICIES:raise ValueError('Unknown V3.1 policy.')
    h,w=shape;remaining=np.arange(len(matches));records=[];events=[];reasons=Counter();attempts=0
    radius=max(24.,cfg['local_radius_fraction']*max(shape));corrected=policy=='local_support'
    def fit(ids,center,phase):
        a=points[matches[ids,0]].copy();b=points[matches[ids,1]].copy()
        if center is None:swap=(a[:,0]>b[:,0])|((a[:,0]==b[:,0])&(a[:,1]>b[:,1]))
        else:swap=np.linalg.norm(a-center,axis=1)>np.linalg.norm(b-center,axis=1)
        original=a.copy();a[swap]=b[swap];b[swap]=original[swap]
        all_a,all_b=a,b
        matrix,keep=base.estimate(a,b,cfg)
        event={'phase':phase,'n_candidates':len(ids),'n_inliers':int(keep.sum()) if keep is not None else 0,
               'inlier_ratio':float(keep.mean()) if keep is not None else 0.,'accepted_records':0}
        events.append(event)
        def reject(reason):event['status']=reason;reasons[phase+':'+reason]+=1;return []
        if matrix is None:return reject('no_valid_transform')
        if keep.sum()<4:return reject('fewer_than_four_inliers')
        ratio=(cfg['global_min_inlier_ratio'] if phase=='global' else cfg['local_min_inlier_ratio']) if corrected else cfg['min_inlier_ratio']
        if keep.mean()<ratio:return reject('inlier_ratio')
        good=ids[keep];inlier_positions=np.flatnonzero(keep);a=a[keep];b=b[keep]
        if phase=='global' and len(a)>=2*cfg['hdbscan_min_cluster_size']:
            joint=np.column_stack([a/np.array([w,h]),b/np.array([w,h])])
            labels=HDBSCAN(min_cluster_size=int(cfg['hdbscan_min_cluster_size']),min_samples=3,
                           allow_single_cluster=True,n_jobs=1).fit_predict(joint)
        else:labels=np.zeros(len(a),int)
        labels_used=sorted(set(labels)-{-1})
        event['spatial_groups']=len(labels_used);event['density_noise_points']=int((labels==-1).sum())
        if corrected:labels_used.sort(key=lambda label:(-int((labels==label).sum()),label))
        accepted=[]
        for label in labels_used:
            group=labels==label;required=base.support_required(layout,a[group],cfg)
            if group.sum()<required:reasons[phase+':group_support']+=1;continue
            m,k=base.estimate(a[group],b[group],cfg)
            if m is None:reasons[phase+':group_transform']+=1;continue
            if k.sum()<required:reasons[phase+':refit_support']+=1;continue
            if corrected and k.mean()<cfg['local_min_inlier_ratio']:
                reasons[phase+':refit_ratio']+=1;continue
            if corrected:
                accepted_positions=inlier_positions[group][k]
                local_ratio=local_inlier_ratio(all_a,all_b,np.arange(len(ids)),accepted_positions,
                                               padding=max(3.,cfg['ransac_threshold']))
                event['minimum_local_support_ratio']=min(event.get('minimum_local_support_ratio',1.),local_ratio)
                if local_ratio<cfg['local_min_inlier_ratio']:
                    reasons[phase+':local_support_ratio']+=1;continue
            records.append(base.canonical(base.Cluster(a[group][k],b[group][k],m,phase)))
            accepted.extend(good[group][k].tolist());event['accepted_records']+=1
            if len(records)>=cfg['max_records']:break
        event['status']='accepted' if accepted else 'no_supported_group'
        if not accepted:reasons[phase+':no_supported_group']+=1
        return accepted
    for _ in range(cfg['global_models']):
        if len(remaining)<4 or len(records)>=cfg['max_records']:break
        used=fit(remaining,None,'global');attempts+=1
        if not used:break
        remaining=remaining[~np.isin(remaining,used)]
    panel_boxes=layout.get('panels',[])[:min(8,cfg['local_trials']//2)]
    for trial in range(cfg['local_trials']):
        if len(remaining)<4 or len(records)>=cfg['max_records']:break
        a=points[matches[remaining,0]];b=points[matches[remaining,1]];panel_trial=trial<len(panel_boxes)
        if panel_trial:
            x0,y0,x1,y1=panel_boxes[trial];center=np.array([(x0+x1)/2,(y0+y1)/2])
            inside=lambda p:(p[:,0]>=x0)&(p[:,0]<x1)&(p[:,1]>=y0)&(p[:,1]<y1)
            close=inside(a)|inside(b)
        else:
            endpoints=points[matches[remaining].ravel()];tree=cKDTree(endpoints)
            step=max(1,len(endpoints)//cfg['max_density_centers']);centers=endpoints[::step][:cfg['max_density_centers']]
            counts=tree.query_ball_point(centers,radius,return_length=True,workers=1);center=centers[int(np.argmax(counts))]
            close=(np.linalg.norm(a-center,axis=1)<=radius)|(np.linalg.norm(b-center,axis=1)<=radius)
        subset=remaining[close];used=fit(subset,center,'local') if len(subset)>=4 else [];attempts+=1
        if used or not panel_trial:remaining=remaining[~np.isin(remaining,used if used else subset)]
    return records,{'ransac_attempts':attempts,'n_clusters':len(records),'global_records':sum(r.phase=='global' for r in records),
        'local_records':sum(r.phase=='local' for r in records),'n_unexplained_matches':len(remaining),
        'record_cap_reached':len(records)>=cfg['max_records'],'rejections':dict(reasons),'fits':events}


def evidence(points,descriptors,shape,layout,cfg):
    allowed=base.valid_mask(layout,shape)
    x=np.clip(np.rint(points[:,0]).astype(int),0,shape[1]-1);y=np.clip(np.rint(points[:,1]).astype(int),0,shape[0]-1)
    keep=allowed[y,x];p=points[keep];d=np.ascontiguousarray(descriptors[keep])
    ids,dist=neighbor_search(d,cfg);pairs,stats=candidates(ids,dist,p,shape,cfg)
    branches={};diagnostics={}
    for policy in POLICIES:
        branches[policy],fit=robust_clusters(p,pairs[policy],shape,layout,cfg,policy)
        diagnostic=stats['k5_only' if policy=='k5_only' else 'selective']
        diagnostics[policy]={'n_allowed_features':len(p),**diagnostic,**fit}
    return branches,diagnostics


def masks(records,shape,layout,cfg,variant):
    if variant not in VARIANTS:raise ValueError('Unknown V3.1 variant.')
    return base.masks_from_clusters(records,shape,layout,cfg,'no_merge' if variant=='selective_no_merge' else 'main')
