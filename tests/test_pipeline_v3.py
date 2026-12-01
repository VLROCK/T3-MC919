"""End-to-end resumable evidence and official scoring on a synthetic fixture."""
from argparse import Namespace
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import pytest

from forgery import pipeline_v3
from forgery.cli import file_hash,write_json
from forgery.v3_artifacts import digest,read_json


def test_cache_resume_scoring_and_corruption(tmp_path,monkeypatch):
    from forgery import detectors_v3
    root=tmp_path/'raw';root.mkdir();rng=np.random.default_rng(42)
    image=np.full((128,256,3),100,np.uint8)
    tile=rng.integers(0,256,(64,64,3),dtype=np.uint8)
    image[25:89,15:79]=tile;image[25:89,160:224]=tile
    mask=np.zeros((128,256),np.uint8);mask[25:89,15:79]=1;mask[25:89,160:224]=1
    Image.fromarray(image).save(root/'copy.png');np.save(root/'copy.npy',mask)
    Image.fromarray(np.full_like(image,200)).save(root/'blank.png');rows=[]
    for name,label in [('copy',1),('blank',0)]:
        path=root/(name+'.png');mp=root/(name+'.npy')
        rows.append(dict(image_id=name,case_id=name,group_id=name,image_path=path.name,
            mask_path=mp.name if label else '',mask_sha256=file_hash(mp) if label else '',sha256=file_hash(path),
            pixel_sha256='a'*64,label=label,width=256,height=128,split='val'))
    split=tmp_path/'splits';split.mkdir();manifest=split/'val.csv';pd.DataFrame(rows).to_csv(manifest,index=False)
    config={'matching':{'max_features':3000,'upscale_small':4.,'local_trials':8}}
    cp=tmp_path/'config.json';write_json(cp,config)
    out=tmp_path/'out';args=Namespace(data_root=root,split_dir=split,output_dir=out,config=cp,device='cpu',shards=2,shard=0)
    monkeypatch.setattr(pipeline_v3,'datasets',lambda *args:[('val',root,manifest)])
    class Layout:
        provenance={'panel':'test','text':'test','train_manifest':'test'}
        def __init__(self,*args):pass
        def __call__(self,image):return {'panels':[],'graphs':[],'text':[],'domain_proxies':[],'empty_panel_fallback':True}
    monkeypatch.setattr(detectors_v3,'LayoutPredictor',Layout)
    pipeline_v3.cache_layouts(args)
    for shard in range(2):args.shard=shard;pipeline_v3.cache_matches(args)
    first=out/'geometry/shard_000'/('val_'+digest('copy')+'.json');before=first.stat().st_mtime_ns
    args.shard=0;pipeline_v3.cache_matches(args);assert before==first.stat().st_mtime_ns
    pipeline_v3.analyze(args)
    summary=pd.read_csv(out/'reports/summary.csv')
    assert set(summary.variant)==set(pipeline_v3.VARIANTS) and summary.n_images.eq(2).all()
    main=pd.read_csv(out/'reports/val_main_per_image.csv').set_index('image_id')
    assert main.loc['blank','predicted_label']==0
    assert main.loc['copy','predicted_label']==1 and main.loc['copy','union_dice']>.3
    assert read_json(out/'reports/selected.json')['holdout_evaluated'] is False
    with first.open('a') as stream:stream.write('corrupt')
    with pytest.raises(ValueError,match='geometry record'):pipeline_v3.gather(args,config)
    # Resume must not silently re-seal a completed cache after mutation.
    with pytest.raises(ValueError):pipeline_v3.cache_matches(args)
