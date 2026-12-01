import numpy as np
import pytest
from forgery import matching_v3 as old
from forgery import matching_v31 as new
from forgery.pipeline_v31 import save_records,load_records


def test_fixed_default_and_source_configuration():
    cfg=new.configuration(source_config={'matching':{'neighbors':48,'max_features':1234}})
    assert cfg['neighbors']==5 and cfg['max_features']==1234
    with pytest.raises(ValueError,match='five'):new.configuration({'neighbors':48})


def test_five_neighbors_reject_noise_without_distance_gap():
    points=np.column_stack([np.arange(8)*20,np.zeros(8)]).astype(np.float32)
    ids=np.tile(np.arange(8),(8,1));dist=np.full((8,8),100.,np.float32);dist[0]=[0,10,11,12,13,20,30,40]
    legacy,_=old.g2nn_from_neighbors(ids,dist,points,.7,8,100)
    assert len(legacy)>0
    policies,stats=new.candidates(ids[:,:5],dist[:,:5],points,(100,200),new.configuration())
    assert not len(policies['selective']) and not len(policies['k5_only'])


def test_anchor_is_not_promoted_after_removing_nearby_point():
    points=np.array([[0,0],[1,1],[50,0],[90,0],[120,0]],np.float32)
    ids=np.tile(np.arange(5),(5,1));dist=np.full((5,5),50.,np.float32);dist[0]=[0,1,10,11,30]
    policies,stats=new.candidates(ids,dist,points,(100,200),new.configuration())
    assert (0,2) in map(tuple,policies['k5_only'])
    assert not len(policies['selective'])


def test_budget_prefers_quality_and_represents_different_spatial_pairs():
    p=np.array([[5,5],[10,10],[15,15],[20,20],[150,150],[180,180]],float)
    edges=[((0,1),.2,20),((2,3),.1,10),((4,5),.4,40)]
    selected,stats=new.spatial_budget(edges,p,(200,200),2,2)
    assert set(map(tuple,selected))=={(2,3),(4,5)}
    assert stats['match_cap_reached'] and stats['budget_cells']==2
    shuffled,_=new.spatial_budget(edges[::-1],p,(200,200),2,2)
    assert np.array_equal(selected,shuffled)


def test_quality_budget_does_not_depend_on_feature_ids():
    p=np.array([[5,5],[10,10],[15,15],[20,20],[150,150],[180,180]],float)
    edges=[((0,1),.2,20),((2,3),.1,10),((4,5),.4,40)]
    selected,_=new.spatial_budget(edges,p,(200,200),2,2)
    perm=np.array([4,2,0,5,1,3]);inverse=np.argsort(perm)
    changed=[(tuple(sorted((int(inverse[a]),int(inverse[b])))),r,d) for (a,b),r,d in edges]
    changed_selected,_=new.spatial_budget(changed,p[perm],(200,200),2,2)
    positions=lambda pairs,points:{tuple(sorted(map(tuple,points[pair]))) for pair in pairs}
    assert positions(selected,p)==positions(changed_selected,p[perm])


def test_global_ratio_rejection_is_logged_and_localized_policy_is_distinct(monkeypatch):
    a=np.array([[10+i%5*3,10+i//5*3] for i in range(40)],np.float32);points=np.r_[a,a+[80,0]]
    pairs=np.column_stack([np.arange(40),np.arange(40)+40]);matrix=np.array([[1,0,80],[0,1,0]],float)
    def estimate(src,dst,cfg):
        keep=np.zeros(len(src),bool);keep[:min(4,len(src))]=True
        return matrix.copy(),keep
    monkeypatch.setattr(old,'estimate',estimate)
    cfg=new.configuration({'min_inliers':4,'blot_proxy_inliers':4,'repetitive_proxy_inliers':4,'global_models':1,'local_trials':1})
    records,diag=new.robust_clusters(points,pairs,(100,200),{},cfg,'k5_only')
    assert diag['rejections']['global:inlier_ratio']==1 and diag['fits'][0]['inlier_ratio']==.1
    records,diag=new.robust_clusters(points,pairs,(100,200),{},cfg,'local_support')
    assert diag['global_records']>=1 and diag['fits'][0]['status']=='accepted'


def test_k5_control_reproduces_original_geometry():
    rng=np.random.default_rng(42);image=np.full((100,240,3),100,np.uint8);tile=rng.integers(0,256,(60,60,3),dtype=np.uint8)
    image[20:80,10:70]=tile;image[20:80,160:220]=tile
    cfg=new.configuration({'max_features':1600,'local_trials':4})
    points,descriptors,_=old.extract_features(image,cfg)
    previous,diag=old.geometry(points,descriptors,image.shape[:2],{},cfg)
    branches,stats=new.evidence(points,descriptors,image.shape[:2],{},cfg)
    assert len(previous)==len(branches['k5_only'])>0
    assert diag['n_matches']==stats['k5_only']['n_matches']
    for a,b in zip(previous,branches['k5_only']):
        assert a.phase==b.phase and np.allclose(a.source,b.source) and np.allclose(a.target,b.target) and np.allclose(a.matrix,b.matrix)


def test_local_support_counts_original_distractors_not_only_ransac_inliers(monkeypatch):
    corners=np.array([[10,10],[12,10],[10,12],[12,12]],np.float32)
    a=np.r_[corners,np.tile([[11,11]],(36,1))].astype(np.float32);points=np.r_[a,a+[80,0]]
    pairs=np.column_stack([np.arange(40),np.arange(40)+40]);matrix=np.array([[1,0,80],[0,1,0]],float)
    def estimate(src,dst,cfg):
        keep=np.zeros(len(src),bool);keep[:min(4,len(src))]=True
        return matrix.copy(),keep
    monkeypatch.setattr(old,'estimate',estimate)
    cfg=new.configuration({'min_inliers':4,'blot_proxy_inliers':4,'repetitive_proxy_inliers':4,'global_models':1,'local_trials':1})
    records,diag=new.robust_clusters(points,pairs,(100,200),{},cfg,'local_support')
    assert diag['rejections'].get('global:local_support_ratio')==1
    assert diag['fits'][0]['minimum_local_support_ratio']==.1


def test_empty_features_and_cache_roundtrip(tmp_path):
    points=np.empty((0,2),np.float32);descriptors=np.empty((0,128),np.float32)
    branches,stats=new.evidence(points,descriptors,(50,80),{},new.configuration())
    assert all(not records for records in branches.values())
    path=tmp_path/'empty.npz';save_records(path,branches);restored=load_records(path)
    assert set(restored)==set(new.POLICIES) and all(not records for records in restored.values())


@pytest.mark.parametrize('reflection',[False,True])
def test_masks_preserve_both_copy_ends(reflection):
    a=np.array([[10,10],[30,10],[30,30],[10,30]],np.float32)
    matrix=np.array([[-1 if reflection else 1,0,90],[0,1,0]],float);b=a@matrix[:,:2].T+matrix[:,2]
    record=old.Cluster(a,b,matrix)
    masks,_=new.masks([record],(70,150),{},new.configuration(),'selective')
    assert len(masks)==1 and masks[0][20,20] and masks[0][20,70 if reflection else 110]
