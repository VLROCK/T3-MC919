"""Geometry, deployment parity and frozen mask-factor study contracts."""
import copy
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace
import zipfile

import numpy as np
import pandas as pd
import pytest

from test_cli import experiment
from test_pipeline_v2 import calibrated
from test_pipeline_slurm import usable_pipeline_bash, _fake_project, _calls
from forgery import mask_study as study
from forgery.panel_training import sample_panel

ROOT=Path(__file__).resolve().parents[1]


def external(relative):
    spec=importlib.util.spec_from_file_location('external_study_tool',ROOT/relative)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def test_factor_grid_is_fixed_and_advisory_has_no_neural_veto():
    original={'fusion':{'threshold':.4},'matching':{'text_exclusion':True}}
    grid=list(study.variants(original))
    assert len(grid)==10 and original['fusion']['threshold']==.4
    for name,view,cfg in grid:
        assert cfg['fusion']['threshold']==(.5 if name.endswith('t05') else .8)
        assert cfg['fusion']['fallback_policy']=='disabled'
        assert cfg['matching']==original['matching']
        if name.endswith('advisory'):assert not cfg['fusion']['require_neural_support']
        if name.endswith('no_text'):assert not cfg['fusion']['exclude_text']
        assert view in ('full','panel')


def test_union_dice_distinguishes_wrong_position_from_instance_penalty():
    gt=np.zeros((20,30),bool);gt[2:6,3:7]=1
    far=np.zeros_like(gt);far[10:12,20:22]=1
    bad=study.mask_measures([far],[gt])
    assert bad['zero_overlap'] and bad['union_dice']==0
    good=study.mask_measures([gt,far],[gt])
    assert good['union_dice']>.8 and good['excess_penalty']==.5
    noauth=study.summarize([{'variant':'a','label':1,'predicted_label':1,'score':0,
                            'union_dice':0,'zero_overlap':True}])[0]
    assert noauth['FPR'] is None and noauth['recall']==1


def test_advisory_preserves_verified_geometry_when_network_has_no_foreground():
    from test_hybrid_v2 import record, context, SHAPE
    records=[record()];probability=np.zeros(SHAPE,np.float32)
    configs={name:cfg for name,_,cfg in study.variants({})}
    masks,hard=study.fuse_v2(records,probability,configs['panel_hybrid_hard'],context(records))
    assert not masks and hard['rejected']['neural_support']==1
    masks,advisory=study.fuse_v2(records,probability,configs['panel_hybrid_advisory'],context(records))
    assert len(masks)==1 and not advisory['rejected']
    np.testing.assert_array_equal(masks[0],records[0].source_mask|records[0].target_mask)


def test_panel_crops_keep_native_labels_and_are_independent_of_gt(monkeypatch):
    monkeypatch.setattr('forgery.matching_v2.propose_regions_native',
                        lambda *args:[(0,0,40,20),(0,0,20,20),(20,0,40,20)])
    image=np.arange(20*40*3,dtype=np.uint8).reshape(20,40,3)
    mask=np.zeros((20,40),bool);mask[:,25:]=1
    cfg={'native_panel_crop_probability':1}
    a,b=sample_panel(image,mask,np.random.default_rng(5),cfg)
    c,d=sample_panel(image,~mask,np.random.default_rng(5),cfg)
    np.testing.assert_array_equal(a,c);np.testing.assert_array_equal(b,~d)
    assert a.shape==(20,20,3) and b.shape==(20,20)
    same,_=sample_panel(image,mask,np.random.default_rng(5),{'native_panel_crop_probability':0})
    assert same is image


def test_training_dataset_calls_opt_in_panel_sampler_before_letterbox(monkeypatch):
    from forgery.training import ForgeryDataset
    frame=pd.DataFrame([{'image_id':'train:one','case_id':'one','group_id':'g1','split':'train','label':1}])
    config={'model':{'family':'cnn','input_size':32,'mean':[0,0,0],'std':[1,1,1]},
            'augmentation':{'version':2,'native_panel_crop_probability':1}}
    dataset=ForgeryDataset(frame,Path('.'),config,True)
    image=np.full((20,40,3),100,np.uint8);mask=np.ones((20,40),bool)
    monkeypatch.setattr(dataset,'_read_record',lambda index:(image.copy(),mask.copy()))
    monkeypatch.setattr('forgery.augment_v2.augment_v2_sample',lambda ds,index,img,gt,rng:(img,gt))
    called=[]
    def sample(img,gt,rng,cfg):
        called.append(True)
        return img[:10,:20],gt[:10,:20]
    monkeypatch.setattr('forgery.panel_training.sample_panel',sample)
    result=dataset[0]
    assert called and result['image'].shape==(3,32,32)
    assert result['mask'].any()


def test_pair_retrieval_uses_embeddings_for_ranking_and_gt_only_for_targets():
    tool=external('scripts/probe_panel_retrieval.py')
    mask=np.zeros((10,30),bool);mask[2:5,2:5]=1;mask[2:5,12:15]=1
    pairs=tool.pair_targets([(0,0,10,10),(10,0,20,10),(20,0,30,10)],[mask],min_pixels=1)
    assert pairs=={(0,1)}
    rows=tool.rank_queries(np.array([[1.,0],[.99,.01],[0,1.]]),pairs)
    assert len(rows)==2 and all(r['hit_at_1'] for r in rows)
    assert all(r['source_panel'] not in r['ranked_panels'] for r in rows)


def test_cache_analysis_resume_integrity_and_reserved_test_guard(calibrated,tmp_path,monkeypatch):
    root,splits,config_path,classical,checkpoints,caches,_=calibrated
    v2=tmp_path/'v2'
    shutil.copytree(classical,v2/'evidence/val/classical')
    shutil.copytree(caches['cnn'],v2/'evidence/val/cnn')
    class Fake:
        def __init__(self,*args,**kwargs):self.neural=self
        def predict_proba(self,image):return np.zeros(image.shape[:2],np.float32)
        def evidence(self,image,matching_diagnostics=None):
            return [],self.predict_proba(image),matching_diagnostics
    monkeypatch.setattr(study,'V2Predictor',Fake)
    args=SimpleNamespace(config=config_path,data_root=root,split_dir=splits,v2=v2,
            sets=['val'],models=['cnn'],checkpoint=[f'cnn={checkpoints["cnn"]}'],
            output=tmp_path/'study',device='cpu')
    args.output.mkdir()
    study.cache(args);study.analyze(args)
    table=pd.read_csv(args.output/'comparison_cnn.csv')
    assert len(table)==10 and set(table.n_images)=={len(pd.read_csv(splits/'val.csv'))}
    assert not table.selection_allowed.any()
    study.cache(args);study.analyze(args)
    # New weights have no old panel cache: exercise recomputation and ensure the
    # second report does not overwrite the original checkpoint comparison.
    args.models=['cnn_panel_aug'];args.checkpoint=[f'cnn_panel_aug={checkpoints["cnn"]}']
    study.cache(args);study.analyze(args)
    assert (args.output/'comparison_cnn.csv').exists()
    assert (args.output/'comparison_cnn_panel_aug.csv').exists()
    npz=next((args.output/'probabilities/val/cnn_panel_aug').glob('*.npz'));npz.write_bytes(b'tampered')
    with pytest.raises(ValueError,match='changed'):study.cache(args)
    with pytest.raises(ValueError,match='refuses'):study.guarded_frame(splits/'test.csv',root)


def test_three_way_parity_bundle_keeps_original_images_and_new_comparator(calibrated,tmp_path):
    root,splits,_,_,_,_,output=calibrated
    tool=external('scripts/kaggle_parity.py')
    subset=tmp_path/'parity'
    tool.prepare_subset(root,splits/'val.csv',output/'classical/predictions.csv',subset,samples=4)
    actual=subset/'expected.csv'
    archive=tmp_path/'parity_cluster.zip'
    tool.bundle_cluster(subset,actual,archive)
    with zipfile.ZipFile(archive) as z:
        assert 'cluster.csv' in z.namelist()
        assert len(z.namelist())==len(set(z.namelist()))
        z.extractall(tmp_path/'transport')
    transported=tmp_path/'transport'
    result=tool.compare(transported,actual,tmp_path/'result.json',transported/'cluster.csv')
    assert result['all_exact'] and result['reference_sha256']==result['actual_sha256']
    with pytest.raises(ValueError,match='even'):tool.prepare_subset(root,splits/'val.csv',actual,tmp_path/'other',3)


def test_resource_limits_and_training_scope():
    import yaml
    config=yaml.safe_load((ROOT/'configs/cnn_panel_training.yaml').read_text())
    assert config['training']['epochs']==20 and config['augmentation']['native_panel_crop_probability']==.5
    for name in ('mask_cache.sbatch','mask_analyze.sbatch'):
        text=(ROOT/'slurm'/name).read_text()
        assert '--mem=16G' in text and '--cpus-per-task=4' in text and '--nodes=1' in text
        assert 'final-test' not in text
    assert '--gres' not in (ROOT/'slurm/mask_analyze.sbatch').read_text()


def test_collector_never_copies_weights_probabilities_or_raw_controls(tmp_path):
    tool=external('scripts/collect_mask_study.py')
    source=tmp_path/'study';training=tmp_path/'training';dest=tmp_path/'results'
    for base,files in [(source,['probabilities/val/model/metadata.json','probabilities/val/model/data.npz',
                              'analysis/val/model/summary.csv','analysis/val/model/example.png']),
                       (training,['best.pt','history.json'])]:
        for file in files:
            path=base/file;path.parent.mkdir(parents=True,exist_ok=True);path.write_text('fixture')
    tool.main(['--study',str(source),'--training',str(training),'--output',str(dest)])
    assert (dest/'study/analysis/val/model/summary.csv').exists()
    assert (dest/'training/history.json').exists()
    assert not list(dest.rglob('*.pt')) and not list(dest.rglob('*.npz'))
    assert not (dest/'study/probabilities').exists()


@pytest.mark.parametrize('name',['mask_cache.sbatch','mask_analyze.sbatch','submit_mask_study.sh'])
def test_shell_syntax(name,usable_pipeline_bash):
    result=subprocess.run([usable_pipeline_bash,'-n',(ROOT/'slurm'/name).as_posix()],
                          capture_output=True,text=True,timeout=10)
    assert result.returncode==0,result.stderr


def test_submission_is_serial_with_one_training_and_failure_cleanup(tmp_path,usable_pipeline_bash):
    def setup(path):
        project,env=_fake_project(path)
        shutil.copyfile(ROOT/'slurm/submit_mask_study.sh',project/'slurm/submit_mask_study.sh')
        for name in ['pipeline_v2_db/calibration/selected.json','pipeline_v2_db/evidence/val/classical/metadata.json',
                     'cnn/best.pt','vit/best.pt','pipeline_v1/dino/best.pt']:
            target=project/'outputs'/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_text('fixture')
        return project,env
    project,env=setup(tmp_path/'success')
    result=subprocess.run([usable_pipeline_bash,(project/'slurm/submit_mask_study.sh').as_posix()],
                          env=env,capture_output=True,text=True,timeout=20)
    assert result.returncode==0,result.stderr
    calls=_calls(env['FAKE_SBATCH_LOG'])
    assert len(calls)==5
    assert [c[-1] for c in calls]==['slurm/mask_cache.sbatch','slurm/mask_analyze.sbatch',
        'slurm/train_v2_optional.sbatch','slurm/mask_cache.sbatch','slurm/mask_analyze.sbatch']
    for i,call in enumerate(calls[1:],1):assert f'--dependency=afterok:{100+i}' in call
    assert 'PARITY PENDING' in result.stdout
    project,env=setup(tmp_path/'failure');env['FAKE_FAIL_AT']='103'
    result=subprocess.run([usable_pipeline_bash,(project/'slurm/submit_mask_study.sh').as_posix()],
                          env=env,capture_output=True,text=True,timeout=20)
    assert result.returncode!=0
    assert Path(env['FAKE_SCANCEL_LOG']).read_text().strip()=='101 102'
