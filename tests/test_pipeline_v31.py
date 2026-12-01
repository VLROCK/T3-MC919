from argparse import Namespace
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import pytest
from forgery import pipeline_v31 as pipeline
from forgery import matching_v31 as matching
from forgery.cli import write_json,file_hash
from forgery.data import load_manifest
from forgery.v3_artifacts import sources,digest,read_json


def fixture(args_root,monkeypatch):
    raw=args_root/'raw';raw.mkdir();split=args_root/'splits';split.mkdir();parent=args_root/'v3';out=args_root/'v31'
    rng=np.random.default_rng(42);image=np.full((128,256,3),100,np.uint8);tile=rng.integers(0,256,(64,64,3),dtype=np.uint8)
    image[25:89,15:79]=tile;image[25:89,160:224]=tile;mask=np.zeros((128,256),np.uint8);mask[25:89,15:79]=1;mask[25:89,160:224]=1
    Image.fromarray(image).save(raw/'copy.png');np.save(raw/'copy.npy',mask);Image.fromarray(np.full_like(image,150)).save(raw/'blank.png')
    rows=[]
    for name,label in [('copy',1),('blank',0)]:
        rows.append(dict(image_id=name,case_id=name,group_id=name,image_path=name+'.png',mask_path=name+'.npy' if label else '',
            mask_sha256=file_hash(raw/(name+'.npy')) if label else '',sha256=file_hash(raw/(name+'.png')),pixel_sha256='a'*64,
            label=label,width=256,height=128,split='val'))
    frame=pd.DataFrame(rows);manifest=split/'val.csv';frame.to_csv(manifest,index=False)
    train=frame.iloc[[1]].copy();train['split']='train';train['group_id']='train';train.to_csv(split/'train.csv',index=False)
    source_config={'matching':{'max_features':1800,'local_trials':4}};models={'panel':'a'*64,'text':'b'*64,'train_manifest':file_hash(split/'train.csv')}
    selected={'config':source_config,'sources':sources(),'models':models,'validation_manifest_sha256':file_hash(manifest)}
    write_json(parent/'reports/selected.json',selected)
    write_json(parent/'reports/summary.json',{'experiments':[]})
    write_json(parent/'reports/complete.json',{'complete':True,'sources':sources(),
        'selected_sha256':file_hash(parent/'reports/selected.json'),'summary_sha256':file_hash(parent/'reports/summary.json')})
    pd.DataFrame({'image_id':frame.image_id,'group_id':frame.group_id,'label':frame.label,'predicted_label':[0,0],'score':[0.,1.]}).to_csv(parent/'reports/val_main_per_image.csv',index=False)
    signature={'kind':'layout','manifest':file_hash(manifest),'config':source_config,'sources':sources(),'models':models}
    layouts=parent/'layouts/val';entries={}
    for row in frame.itertuples(index=False):
        relative=digest(row.image_id)+'.json'
        write_json(layouts/relative,{'signature':digest(signature),'image_id':row.image_id,
            'layout':{'panels':[],'graphs':[],'text':[],'domain_proxies':[],'empty_panel_fallback':True}})
        entries[relative]=file_hash(layouts/relative)
    write_json(layouts/'metadata.json',{'complete':True,'signature':signature,'entries':entries})
    config=args_root/'config.json';write_json(config,{'matching':{'neighbors':5},'pilot':{'seed':2026,'cases':4,'image_size':128,'patch_size':40,'max_features':1200}})
    args=Namespace(source_dir=parent,output_dir=out,data_root=raw,split_dir=split,config=config,shards=2,shard=0,threads=2)
    monkeypatch.setattr(pipeline.previous,'datasets',lambda *args:[('val',raw,manifest)])
    return args,frame


def test_reuses_layouts_resumes_and_scores_without_loading_models(tmp_path,monkeypatch):
    args,frame=fixture(tmp_path,monkeypatch);chosen,experiment,cfg,_=pipeline.source_context(args,check_records=True)
    parent_sha=file_hash(args.source_dir/'layouts/val/metadata.json')
    write_json(args.output_dir/'pilot/complete.json',{'passed':True,'signature':pipeline.pilot_signature(args,chosen,experiment,cfg)})
    for index in range(2):args.shard=index;pipeline.cache(args)
    info=args.output_dir/'geometry/shard_000'/('val_'+digest('copy')+'.json');mtime=info.stat().st_mtime_ns
    args.shard=0;pipeline.cache(args);assert info.stat().st_mtime_ns==mtime
    pipeline.analyze(args)
    selected=read_json(args.output_dir/'reports/selected.json')
    assert selected['variant'] in matching.VARIANTS and not selected['retraining_performed']
    per=pd.read_csv(args.output_dir/'reports/val_k5_only_per_image.csv').set_index('image_id')
    assert per.loc['copy','predicted_label']==1 and per.loc['blank','predicted_label']==0
    assert per.loc['copy','union_dice']>.3
    assert file_hash(args.source_dir/'layouts/val/metadata.json')==parent_sha
    with info.open('a') as stream:stream.write('corrupt')
    with pytest.raises(ValueError):pipeline.gather(args)
    with pytest.raises(ValueError):pipeline.cache(args)


def test_source_layout_tampering_is_not_resealed(tmp_path,monkeypatch):
    args,frame=fixture(tmp_path,monkeypatch)
    path=args.source_dir/'layouts/val'/(digest('copy')+'.json')
    value=read_json(path);value['layout']['text']=[[0,0,5,5]];write_json(path,value)
    with pytest.raises(ValueError,match='layout'):pipeline.source_context(args,check_records=True)
    with pytest.raises(ValueError,match='layout'):pipeline.cache(args)


def test_renamed_test_manifest_is_rejected(tmp_path,monkeypatch):
    args,frame=fixture(tmp_path,monkeypatch);frame['split']='test';frame.to_csv(args.split_dir/'val.csv',index=False)
    with pytest.raises(ValueError):pipeline.source_context(args)


def test_output_cannot_be_inside_preserved_v3(tmp_path):
    with pytest.raises(ValueError,match='preserved V3'):
        pipeline.main(['preflight','--source-dir',str(tmp_path/'parent'),'--output-dir',str(tmp_path/'parent/nested')])
