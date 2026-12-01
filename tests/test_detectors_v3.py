"""Data separation and geometry contracts for weak/synthetic detector training."""
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import pytest
import yaml

from forgery.cli import file_hash
from forgery.detectors_v3 import prepare_detectors,verify_dataset,LayoutPredictor,domain_proxy


def fixture_manifest(tmp_path):
    root=tmp_path/'raw';root.mkdir();rows=[]
    for i in range(12):
        path=root/f'{i}.png';image=np.full((48,80,3),40+i*10,np.uint8);Image.fromarray(image).save(path)
        rows.append(dict(image_id=str(i),case_id=str(i),group_id=f'g{i}',image_path=path.name,
            mask_path='',mask_sha256='',sha256=file_hash(path),pixel_sha256='a'*64,label=0,width=80,height=48,split='train'))
    manifest=tmp_path/'train.csv';pd.DataFrame(rows).to_csv(manifest,index=False)
    return root,manifest


def test_prepare_disjoint_provenance_and_tamper_rejected(tmp_path,monkeypatch):
    from forgery import text_regions,detectors_v3
    root,manifest=fixture_manifest(tmp_path);assets=tmp_path/'assets';assets.mkdir();(assets/'Arial.ttf').write_bytes(b'fixture-font')
    monkeypatch.setattr(text_regions,'check_cached_text_model',lambda:{'sha256':'b'*64})
    # Text detector labels are independent from forgery GT. Inject the generic
    # teacher boundary to avoid loading a large ONNX model in this contract test.
    def text(rows,data_root,rng,size,font):
        row=rows[int(rng.integers(len(rows)))];return Image.new('RGB',(size,size)),[[3,4,20,18]],[0],[row.image_id]
    monkeypatch.setattr(detectors_v3,'text_sample',text)
    config={'seed':42,'detectors':{'panel_train_images':3,'panel_val_images':2,'text_train_images':3,'text_val_images':2,'image_size':128}}
    output=tmp_path/'dataset';prepare_detectors(root,manifest,config,output,assets)
    meta=verify_dataset(output);assert meta['train_only'] and meta['complete']
    usage=pd.read_csv(output/'source_usage.csv',dtype={'image_id':str})
    assert not set(usage[usage.partition=='train'].image_id)&set(usage[usage.partition=='val'].image_id)
    for task in ('panel','text'):
        data=yaml.safe_load((output/task/'dataset.yaml').read_text());assert Path(data['path'])==(output/task).resolve()
        for path in (output/task/'labels').rglob('*.txt'):
            for line in path.read_text().splitlines():
                _,x,y,w,h=map(float,line.split());assert 0<x<=1 and 0<y<=1 and 0<w<=1 and 0<h<=1
    prepare_detectors(root,manifest,config,output,assets) # checksum-verified no-op
    (output/'source_usage.csv').write_text('changed')
    with pytest.raises(ValueError,match='provenance'):verify_dataset(output)


def test_rgb_to_bgr_and_native_boxes_in_layout():
    import torch
    class Boxes:
        xyxy=torch.tensor([[1.2,2.8,19.2,15.1]]);cls=torch.tensor([0]);conf=torch.tensor([.9])
    class Model:
        def predict(self,source,**kwargs):
            assert source[0,0].tolist()==[30,20,10]
            return [type('Result',(),{'boxes':Boxes()})()]
    model=LayoutPredictor.__new__(LayoutPredictor);model.panel=model.text=Model();model.device='cpu'
    model.cfg={'image_size':640,'panel_confidence':.25,'graph_confidence':.6,'text_sizes':[640,1280],'text_confidence':.3,'text_padding':1}
    image=np.empty((20,40,3),np.uint8);image[:]=[10,20,30];layout=model(image)
    assert layout['panels']==[[1,2,20,16]] and layout['text']==[[0,1,21,17]]
    assert layout['empty_panel_fallback'] is False


def test_gray_strip_proxy_is_explicit_not_biomedical_label():
    assert domain_proxy(np.full((20,120,3),120,np.uint8))=='gray_strip'
    assert domain_proxy(np.full((30,30,3),120,np.uint8))=='other'
