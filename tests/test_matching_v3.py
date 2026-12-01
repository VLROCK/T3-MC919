import numpy as np
import cv2
import pytest

from forgery.matching_v3 import (Cluster,configuration,estimate,extract_features,
    g2nn_from_neighbors,valid_mask,endpoint_masks,masks_from_clusters,consolidate,detect)
from forgery.pipeline_v3 import save_clusters,load_clusters,development_frame,bootstrap_delta
from forgery.detectors_v3 import inner_partition,train_sources,panel_sample,save_yolo


def record(dx=70,dy=5,reflection=False):
    points=np.array([[10,10],[20,10],[30,10],[10,20],[20,20],[30,20],
                     [10,30],[20,30],[30,30],[15,15],[25,15],[15,25]],np.float32)
    m=np.array([[-1 if reflection else 1,0,dx],[0,1,dy]],float)
    return Cluster(points,points@m[:,:2].T+m[:,2],m)


@pytest.mark.parametrize('reflection',[False,True])
def test_transform_and_both_copy_ends(reflection):
    r=record(90,5,reflection);cfg=configuration()
    m,keep=estimate(r.source,r.target,cfg)
    assert keep.all() and np.allclose(m,r.matrix,atol=1e-4)
    masks,diag=masks_from_clusters([r],(80,150),{},cfg)
    assert len(masks)==1 and masks[0][20,20] and masks[0][25,70 if reflection else 110]
    a,b=endpoint_masks(r,(80,150),cfg)
    assert a.sum()>100 and b.sum()>100
    assert abs(int(a.sum())-int(b.sum()))<5


def test_g2nn_prefix_excludes_self_and_spatial_neighbors():
    p=np.array([[0,0],[1,1],[50,0],[90,0],[120,0]],np.float32)
    ii=np.tile(np.arange(5),(5,1));dd=np.full((5,5),.8);dd[0]=[0,.01,.1,.11,.8]
    edges,diag=g2nn_from_neighbors(ii,dd,p,.7,10,100)
    assert (0,2) in map(tuple,edges) and (0,3) in map(tuple,edges)
    assert (0,1) not in map(tuple,edges)
    assert (0,4) not in map(tuple,edges)
    assert all(a!=b for a,b in edges)


def test_ambiguous_descriptors_are_rejected():
    p=np.column_stack([np.arange(4)*20,np.zeros(4)])
    ii=np.tile(np.arange(4),(4,1));dd=np.ones((4,4))
    edges,diag=g2nn_from_neighbors(ii,dd,p,.7,10,100)
    assert len(edges)==0 and diag['ambiguous_queries']==4


def test_original_coordinates_after_fourfold_upscale(monkeypatch):
    class Sift:
        def detectAndCompute(self,image,mask):
            assert image.shape==(160,240)
            return [cv2.KeyPoint(80.,40.,3)],np.ones((1,128),np.float32)
    monkeypatch.setattr(cv2,'SIFT_create',lambda **kw:Sift())
    points,_,stats=extract_features(np.zeros((40,60,3),np.uint8))
    assert np.allclose(points,[[20,10]]) and stats['scale_x']==4


def test_layout_ablations_and_graph_fallback():
    layout={'panels':[[0,0,80,60]],'text':[[0,0,10,10]],'graphs':[[40,0,60,60]]}
    a=valid_mask(layout,(60,100));b=valid_mask(layout,(60,100),'no_panels');c=valid_mask(layout,(60,100),'no_text')
    assert not a[5,5] and not a[20,50] and not a[20,90]
    assert b[20,50] and b[20,90] and not b[5,5]
    assert c[5,5] and not c[20,50]
    assert not valid_mask({'graphs':[[0,0,20,20]]},(60,100))[5,5]


def test_cluster_merging_changes_instance_count_but_preserves_ends():
    r=record();shift=np.array([1,1]);s=Cluster(r.source+shift,r.target+shift,r.matrix)
    assert len(consolidate([r,s],(100,200),configuration()))==1
    assert len(masks_from_clusters([r,s],(100,200),{},variant='main')[0])==1
    assert len(masks_from_clusters([r,s],(100,200),{},variant='no_merge')[0])==2
    far=record(200);far=Cluster(far.source+[300,0],far.target+[300,0],far.matrix)
    assert len(consolidate([r,far],(100,700),configuration()))==2


def test_npz_roundtrip_and_empty_branches(tmp_path):
    r=record();path=tmp_path/'g.npz';save_clusters(path,{'main':[r],'no_panels':[],'no_text':[r]})
    restored=load_clusters(path)
    assert not restored['no_panels']
    assert np.array_equal(restored['main'][0].source,r.source)
    assert np.array_equal(restored['main'][0].matrix,r.matrix)


def test_no_neural_veto_and_global_ablation():
    r=record();r.phase='local'
    assert masks_from_clusters([r],(80,150),{})[0]
    assert not masks_from_clusters([r],(80,150),{},variant='global_only')[0]


def test_blank_image_is_authentic():
    masks,diag=detect(np.full((80,120,3),255,np.uint8),{})
    assert not masks and diag['extraction']['n_features']==0


def test_inner_split_groups_disjoint():
    import pandas as pd
    frame=pd.DataFrame({'group_id':np.repeat([f'g{i}' for i in range(30)],2)})
    a,b=inner_partition(frame,42)
    assert not set(a.group_id)&set(b.group_id)
    assert len(a)+len(b)==len(frame)


def test_test_partition_is_rejected_before_image_read(tmp_path):
    import pandas as pd
    frame=pd.DataFrame([dict(image_id='1',case_id='1',group_id='1',image_path='missing.png',
        mask_path='',label=0,width=20,height=20,split='test')]);path=tmp_path/'test.csv';frame.to_csv(path,index=False)
    with pytest.raises(ValueError):train_sources(path,tmp_path)
    with pytest.raises(ValueError):development_frame(path,tmp_path)


def test_group_bootstrap_pairs_images_within_groups():
    import pandas as pd
    result=bootstrap_delta(pd.DataFrame({'group_id':['a','a','b']}),[1,1,1],[0,0,0])
    assert result['delta']==1 and result['descriptive_95_interval']==[1,1] and result['groups']==2
