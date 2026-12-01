"""Independent bounded implementation inspired by shiba-inu's 2nd-place writeup.

Reference: https://github.com/oshima-yoppi/luc_pub (algorithm, not copied code).
Raw SIFT / anchored G2NN / global and local RANSAC / two-stage consolidation.
The winner's competition-trained weights and inference source are not imported.
All coordinates and masks returned here are in ORIGINAL image geometry.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from time import perf_counter

import cv2
import numpy as np
from scipy.spatial import cKDTree
from sklearn.cluster import HDBSCAN


DEFAULTS = dict(contrast_threshold=.001, max_features=24000, upscale_small=4.,
    small_image_side=1024, max_work_side=4096, max_work_pixels=12_000_000,
    neighbors=48, flann_trees=4, flann_checks=96, query_batch=256, g2nn_alpha=.7,
    max_matches=32000, min_separation=8., separation_fraction=.01,
    ransac_threshold=2., ransac_iters=3000, ransac_confidence=.995,
    max_scale=4., allow_reflection=True, min_inlier_ratio=.2,
    min_inliers=12, blot_proxy_inliers=8, repetitive_proxy_inliers=30,
    global_models=3, local_trials=20, local_radius_fraction=.08,
    max_density_centers=512, max_records=32, hdbscan_min_cluster_size=4,
    stage1_transform_error=.02, stage1_distance_fraction=.2, stage2_iomin=.3,
    min_area_pixels=16, max_instances=32, hull_expansion_fraction=.1,
    hull_min_expansion=3, hull_max_expansion=32, max_mask_pixels=512_000_000,
    seed=42)

VARIANTS = ('main', 'no_panels', 'no_text', 'global_only', 'no_merge', 'hull_only')


def configuration(value=None):
    raw = dict(value or {})
    cfg = {**DEFAULTS, **raw.get('matching', raw)}
    for key in ('max_features','max_work_side','max_work_pixels','neighbors','query_batch',
                'max_matches','ransac_iters','global_models','local_trials','max_records',
                'max_density_centers','min_area_pixels','max_instances','hdbscan_min_cluster_size'):
        if int(cfg[key]) < 1: raise ValueError(f'Invalid positive matching parameter: {key}')
    if cfg['neighbors'] < 3 or not 0 < cfg['g2nn_alpha'] < 1:
        raise ValueError('G2NN requires >=3 neighbors and alpha in (0,1).')
    if not 0 < cfg['ransac_confidence'] < 1 or cfg['ransac_threshold'] <= 0:
        raise ValueError('Invalid RANSAC confidence or residual tolerance.')
    if cfg['max_scale'] < 1 or cfg['max_features'] > 100000 or cfg['max_records'] > 128:
        raise ValueError('Invalid scale or excessive feature/model budget.')
    if min(cfg['min_inliers'],cfg['blot_proxy_inliers'],cfg['repetitive_proxy_inliers']) < 4:
        raise ValueError('At least four inliers are required.')
    for key in ('min_inlier_ratio','stage2_iomin'):
        if not 0 <= cfg[key] <= 1: raise ValueError(f'{key} must be in [0,1].')
    return cfg


@dataclass
class Cluster:
    source: np.ndarray
    target: np.ndarray
    matrix: np.ndarray
    phase: str = 'global'


def valid_mask(layout, shape, variant='main', exclude_text=True):
    h,w=shape
    result=np.zeros(shape,np.uint8)
    regions=layout.get('panels',[])
    if variant=='no_panels' or not regions: result[:]=1
    else:
        for box in regions:
            x0,y0,x1,y1=checked_box(box,shape)
            result[y0:y1,x0:x1]=1
    if variant!='no_panels':
        for box in layout.get('graphs',[]):
            x0,y0,x1,y1=checked_box(box,shape);result[y0:y1,x0:x1]=0
    if exclude_text and variant!='no_text':
        for box in layout.get('text',[]):
            x0,y0,x1,y1=checked_box(box,shape);result[y0:y1,x0:x1]=0
    return result.astype(bool)


def checked_box(box, shape):
    if len(box)!=4 or not np.isfinite(box).all():raise ValueError('Invalid layout box.')
    x0,y0,x1,y1=map(int,box);h,w=shape
    if not (0<=x0<x1<=w and 0<=y0<y1<=h):raise ValueError('Layout box outside original image.')
    return x0,y0,x1,y1


def extract_features(image, config=None):
    cfg=configuration(config)
    if image.dtype!=np.uint8 or image.ndim!=3 or image.shape[2]!=3:
        raise ValueError('Expected uint8 RGB.')
    h,w=image.shape[:2]
    scale=cfg['upscale_small'] if max(h,w)<cfg['small_image_side'] else 1.
    scale=min(scale,cfg['max_work_side']/max(h,w),math.sqrt(cfg['max_work_pixels']/(h*w)))
    gray=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY)
    ww,hh=max(1,round(w*scale)),max(1,round(h*scale))
    work=cv2.resize(gray,(ww,hh),interpolation=cv2.INTER_CUBIC if scale>1 else cv2.INTER_AREA)
    cv2.setRNGSeed(int(cfg['seed']))
    sift=cv2.SIFT_create(nfeatures=int(cfg['max_features']),contrastThreshold=cfg['contrast_threshold'])
    keypoints,desc=sift.detectAndCompute(work,None)
    if desc is None:return np.empty((0,2),np.float32),np.empty((0,128),np.float32),{'scale_x':ww/w,'scale_y':hh/h,'n_features':0}
    order=sorted(range(len(keypoints)),key=lambda i:(-keypoints[i].response,keypoints[i].pt,i))[:cfg['max_features']]
    points=np.asarray([keypoints[i].pt for i in order],np.float32)/np.array([ww/w,hh/h],np.float32)
    return points,np.ascontiguousarray(desc[order],np.float32),{'scale_x':ww/w,'scale_y':hh/h,
        'n_features':len(points),'work_shape':[hh,ww], 'feature_cap_reached':len(keypoints)>=cfg['max_features']}


def g2nn_from_neighbors(indices, distances, points, alpha, minimum_separation, max_matches):
    """Anchored ratio on Euclidean distances, after removing self/nearby points.

    Accept a prefix only if a farther neighbor proves a descriptor-distance gap.
    The anchor is the first spatially eligible neighbor. This makes the source
    implementation's anchored test explicit, rather than its inverted prose ratio.
    """
    result=set();ambiguous=0
    for i,(neighbors,ds) in enumerate(zip(indices,distances)):
        eligible=[(int(j),float(d)) for j,d in zip(neighbors,ds)
                  if j>=0 and j!=i and np.linalg.norm(points[j]-points[i])>=minimum_separation]
        if len(eligible)<2:continue
        nearest=eligible[0][1];cut=None
        for k,(_,distance) in enumerate(eligible[1:],1):
            if distance>max(nearest,1e-8)/alpha:cut=k;break
        if cut is None:ambiguous+=1;continue
        for j,_ in eligible[:cut]:result.add(tuple(sorted((i,j))))
    # Deterministic order and a declared resource cap, never a label-based limit.
    ordered=sorted(result)
    return np.asarray(ordered[:max_matches],np.int32).reshape(-1,2),{
        'ambiguous_queries':ambiguous,'n_matches_before_cap':len(ordered),'match_cap_reached':len(ordered)>max_matches}


def find_matches(points, descriptors, shape, config=None):
    cfg=configuration(config)
    if len(points)<4:return np.empty((0,2),np.int32),{'n_matches_before_cap':0}
    cv2.setRNGSeed(int(cfg['seed']))
    index=cv2.flann_Index(descriptors,dict(algorithm=1,trees=int(cfg['flann_trees'])))
    k=min(int(cfg['neighbors']),len(points));ii=[];dd=[]
    for start in range(0,len(points),int(cfg['query_batch'])):
        ids,distance=index.knnSearch(descriptors[start:start+cfg['query_batch']],k,params=dict(checks=int(cfg['flann_checks'])))
        ii.append(ids);dd.append(np.sqrt(np.maximum(distance,0))) # FLANN index returns squared L2.
    minimum=max(cfg['min_separation'],cfg['separation_fraction']*max(shape))
    return g2nn_from_neighbors(np.concatenate(ii),np.concatenate(dd),points,
                               cfg['g2nn_alpha'],minimum,cfg['max_matches'])


def allowed_transform(matrix, max_scale):
    if matrix is None or matrix.shape!=(2,3) or not np.isfinite(matrix).all():return False
    values=np.linalg.svd(matrix[:,:2],compute_uv=False)
    return bool(values.min()>=1/max_scale and values.max()<=max_scale and values.max()/values.min()<1.05)


def estimate(source,target,cfg):
    if len(source)<4:return None,None
    best=None
    for reflection in (False,True) if cfg['allow_reflection'] else (False,):
        p=source.copy()
        if reflection:p[:,0]*=-1
        cv2.setRNGSeed(int(cfg['seed']))
        matrix,mask=cv2.estimateAffinePartial2D(p,target,method=cv2.RANSAC,
            ransacReprojThreshold=cfg['ransac_threshold'],maxIters=int(cfg['ransac_iters']),
            confidence=cfg['ransac_confidence'],refineIters=10)
        if matrix is None:continue
        if reflection:matrix[:,0]*=-1
        keep=mask.ravel().astype(bool)
        if allowed_transform(matrix,cfg['max_scale']) and (best is None or keep.sum()>best[1].sum()):
            best=matrix,keep
    return best if best else (None,None)


def canonical(cluster):
    a,b=cluster.source,cluster.target
    if tuple(np.median(a,axis=0))>tuple(np.median(b,axis=0)):
        return Cluster(b,a,cv2.invertAffineTransform(cluster.matrix),cluster.phase)
    return cluster


def support_required(layout,source,cfg):
    center=np.median(source,axis=0)
    for item in sorted(layout.get('domain_proxies',[]),key=lambda d:(d['box'][2]-d['box'][0])*(d['box'][3]-d['box'][1])):
        x0,y0,x1,y1=item['box']
        if x0<=center[0]<x1 and y0<=center[1]<y1:
            if item['proxy']=='gray_strip':return cfg['blot_proxy_inliers']
            if item['proxy']=='repetitive':return cfg['repetitive_proxy_inliers']
            break
    return cfg['min_inliers']


def robust_clusters(points,matches,shape,layout,config=None):
    cfg=configuration(config);h,w=shape
    remaining=np.arange(len(matches));records=[];attempts=0
    radius=max(24.,cfg['local_radius_fraction']*max(shape))
    def fit(ids,center,phase):
        a=points[matches[ids,0]].copy();b=points[matches[ids,1]].copy()
        if center is None:swap=(a[:,0]>b[:,0])|((a[:,0]==b[:,0])&(a[:,1]>b[:,1]))
        else:swap=np.linalg.norm(a-center,axis=1)>np.linalg.norm(b-center,axis=1)
        original=a.copy();a[swap]=b[swap];b[swap]=original[swap]
        matrix,keep=estimate(a,b,cfg)
        if matrix is None or keep.sum()<4 or keep.mean()<cfg['min_inlier_ratio']:return []
        good=ids[keep];a=a[keep];b=b[keep]
        if phase=='global' and len(a)>=2*cfg['hdbscan_min_cluster_size']:
            joint=np.column_stack([a/np.array([w,h]),b/np.array([w,h])])
            labels=HDBSCAN(min_cluster_size=int(cfg['hdbscan_min_cluster_size']),min_samples=3,
                           allow_single_cluster=True,n_jobs=1).fit_predict(joint)
        else:labels=np.zeros(len(a),int)
        accepted=[]
        for label in sorted(set(labels)-{-1}):
            group=labels==label
            required=support_required(layout,a[group],cfg)
            if group.sum()<required:continue
            # Refit each spatial cluster independently; unrelated operations do not
            # inherit the transform of a global group merely because it fitted.
            m,k=estimate(a[group],b[group],cfg)
            if m is None or k.sum()<required:continue
            records.append(canonical(Cluster(a[group][k],b[group][k],m,phase)))
            accepted.extend(good[group][k].tolist())
            if len(records)>=cfg['max_records']:break
        return accepted
    for _ in range(cfg['global_models']):
        if len(remaining)<4 or len(records)>=cfg['max_records']:break
        used=fit(remaining,None,'global');attempts+=1
        if not used:break
        remaining=remaining[~np.isin(remaining,used)]
    panel_boxes=layout.get('panels',[])[:min(8,cfg['local_trials']//2)]
    for trial in range(cfg['local_trials']):
        if len(remaining)<4 or len(records)>=cfg['max_records']:break
        a=points[matches[remaining,0]];b=points[matches[remaining,1]]
        panel_trial=trial<len(panel_boxes)
        if panel_trial:
            x0,y0,x1,y1=panel_boxes[trial];center=np.array([(x0+x1)/2,(y0+y1)/2])
            inside=lambda p:(p[:,0]>=x0)&(p[:,0]<x1)&(p[:,1]>=y0)&(p[:,1]<y1)
            close=inside(a)|inside(b)
        else:
            endpoints=points[matches[remaining].ravel()]
            tree=cKDTree(endpoints)
            step=max(1,len(endpoints)//cfg['max_density_centers'])
            centers=endpoints[::step][:cfg['max_density_centers']]
            counts=tree.query_ball_point(centers,radius,return_length=True,workers=1)
            center=centers[int(np.argmax(counts))]
            close=(np.linalg.norm(a-center,axis=1)<=radius)|(np.linalg.norm(b-center,axis=1)<=radius)
        subset=remaining[close]
        used=fit(subset,center,'local') if len(subset)>=4 else [];attempts+=1
        # Failed local region is retired from search (not returned as authentic
        # globally); this bounds repeated RANSAC on the same ambiguous features.
        if used or not panel_trial:remaining=remaining[~np.isin(remaining,used if used else subset)]
    return records,{'ransac_attempts':attempts,'n_clusters':len(records),
                    'n_unexplained_matches':len(remaining),'record_cap_reached':len(records)>=cfg['max_records']}


def geometry(points,descriptors,shape,layout,config=None,variant='main'):
    cfg=configuration(config);allowed=valid_mask(layout,shape,variant)
    x=np.clip(np.rint(points[:,0]).astype(int),0,shape[1]-1)
    y=np.clip(np.rint(points[:,1]).astype(int),0,shape[0]-1)
    keep=allowed[y,x];p=points[keep];d=np.ascontiguousarray(descriptors[keep])
    matches,stats=find_matches(p,d,shape,cfg)
    records,diag=robust_clusters(p,matches,shape,layout,cfg)
    return records,{'n_allowed_features':len(p),'n_matches':len(matches),**stats,**diag}


def bbox(points):
    return np.r_[points.min(axis=0),points.max(axis=0)+1]


def iomin(a,b):
    overlap=np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])).prod()
    return float(overlap/max(1,min(np.maximum(0,a[2:]-a[:2]).prod(),np.maximum(0,b[2:]-b[:2]).prod())))


def transform_error(a,b,diagonal):
    # Relative linear-map error also supports reflection, unlike angle-only
    # decompositions, whose discontinuity at +/-pi can split equivalent models.
    linear=np.linalg.norm(a[:,:2]-b[:,:2])/max(np.linalg.norm(a[:,:2]),np.linalg.norm(b[:,:2]),1e-9)
    translation=np.linalg.norm(a[:,2]-b[:,2])/diagonal
    return max(float(linear),float(translation))


def consolidate(records,shape,cfg,merge=True):
    if not merge:return [[r] for r in records]
    parent=list(range(len(records)))
    def root(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    def union(i,j):parent[root(j)]=root(i)
    diagonal=math.hypot(*shape)
    # Stage 1: geometrically similar neighboring correspondence fragments.
    for i,a in enumerate(records):
        for j in range(i):
            b=records[j]
            if transform_error(a.matrix,b.matrix,diagonal)>cfg['stage1_transform_error']:continue
            gap=max(np.linalg.norm(np.median(a.source,axis=0)-np.median(b.source,axis=0)),
                    np.linalg.norm(np.median(a.target,axis=0)-np.median(b.target,axis=0)))
            if gap<=cfg['stage1_distance_fraction']*diagonal:union(i,j)
    stage1={}
    for i,r in enumerate(records):stage1.setdefault(root(i),[]).append(r)
    groups=list(stage1.values());parent=list(range(len(groups)))
    boxes=[(bbox(np.concatenate([r.source for r in group])),bbox(np.concatenate([r.target for r in group]))) for group in groups]
    # Stage 2: shared source/destination regions connect repeated hypotheses.
    for i,a in enumerate(boxes):
        for j in range(i):
            if max(iomin(x,y) for x in a for y in boxes[j])>=cfg['stage2_iomin']:union(i,j)
    final={}
    for i,group in enumerate(groups):final.setdefault(root(i),[]).extend(group)
    return list(final.values())


def hull(points,shape,expansion):
    mask=np.zeros(shape,np.uint8)
    cv2.fillConvexPoly(mask,cv2.convexHull(np.rint(points).astype(np.int32)),1)
    if expansion:
        kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*expansion+1,2*expansion+1))
        mask=cv2.dilate(mask,kernel)
    return mask.astype(bool)


def endpoint_masks(record,shape,cfg,refine=True):
    errors=np.linalg.norm(record.source@record.matrix[:,:2].T+record.matrix[:,2]-record.target,axis=1)
    tolerance=max(1.,float(errors.mean()+2*errors.std()))
    good=errors<=tolerance
    a,b=record.source[good],record.target[good]
    if len(a)<3:a,b=record.source,record.target
    area=(cv2.contourArea(cv2.convexHull(a.astype(np.float32)))+cv2.contourArea(cv2.convexHull(b.astype(np.float32))))/2
    expansion=int(np.clip(math.sqrt(max(area,0))*cfg['hull_expansion_fraction'],cfg['hull_min_expansion'],cfg['hull_max_expansion']))
    first,second=hull(a,shape,expansion),hull(b,shape,expansion)
    if refine:
        h,w=shape;matrix=record.matrix
        warped=cv2.warpAffine(first.astype(np.uint8),matrix,(w,h),flags=cv2.INTER_NEAREST).astype(bool)
        back=cv2.warpAffine(second.astype(np.uint8),cv2.invertAffineTransform(matrix),(w,h),flags=cv2.INTER_NEAREST).astype(bool)
        # Symmetric geometric support with the measured reprojection tolerance.
        # No pixel classifier or semantic confidence may veto these regions.
        radius=min(8,max(1,math.ceil(tolerance)))
        kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,2*radius+1))
        first &= cv2.dilate(back.astype(np.uint8),kernel).astype(bool)
        second &= cv2.dilate(warped.astype(np.uint8),kernel).astype(bool)
    return first,second


def masks_from_clusters(records,shape,layout,config=None,variant='main'):
    cfg=configuration(config)
    if variant not in VARIANTS:raise ValueError('Unknown V3 variant.')
    if int(np.prod(shape))*max(1,len(records))>cfg['max_mask_pixels']:
        raise MemoryError('Original-resolution masks exceed the declared pixel budget.')
    if variant=='global_only':records=[r for r in records if r.phase=='global']
    groups=consolidate(records,shape,cfg,merge=variant!='no_merge')
    allowed=valid_mask(layout,shape,variant)
    masks=[]
    for group in groups:
        mask=np.zeros(shape,bool)
        # Refit compatible fragments together; different transforms in a stage-2
        # group retain their separate maps and contribute to one instance.
        batches=[]
        for r in group:
            target=next((b for b in batches if transform_error(b[0].matrix,r.matrix,math.hypot(*shape))<cfg['stage1_transform_error']),None)
            if target is None:batches.append([r])
            else:target.append(r)
        for batch in batches:
            r=batch[0]
            if len(batch)>1:
                a=np.concatenate([x.source for x in batch]);b=np.concatenate([x.target for x in batch])
                matrix,good=estimate(a,b,cfg)
                if matrix is not None:r=Cluster(a[good],b[good],matrix,r.phase)
            a,b=endpoint_masks(r,shape,cfg,refine=variant!='hull_only');mask|=a|b
        mask &= allowed
        if mask.sum()>=cfg['min_area_pixels'] and not any(np.array_equal(mask,old) for old in masks):masks.append(mask)
        if len(masks)>=cfg['max_instances']:break
    return masks,{'n_geometric_records':len(records),'n_groups':len(groups),'n_instances':len(masks)}


def detect(image,layout,config=None,variant='main'):
    start=perf_counter();points,descriptors,extraction=extract_features(image,config)
    branch=variant if variant in ('no_panels','no_text') else 'main'
    records,diag=geometry(points,descriptors,image.shape[:2],layout,config,branch)
    masks,post=masks_from_clusters(records,image.shape[:2],layout,config,variant)
    return masks,{'extraction':extraction,'matching':diag,'postprocess':post,'seconds':perf_counter()-start}
