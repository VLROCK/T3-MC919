"""Own YOLO layout models: train-only weak/synthetic labels, no winner weights.

Classes are content/graph, NOT manually verified biological modalities. DBNet
pseudo text labels have no human correction; detector metrics measure this
synthetic/weak target and cannot certify scientific-domain detection accuracy.
"""
from __future__ import annotations
import math
import os
from pathlib import Path
import time

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
import yaml

from .cli import file_hash, write_json
from .data import load_manifest, load_rgb, resolve_path, verify_manifest_files
from .v3_artifacts import digest, sources, environment, guard_directory, read_json

ULTRALYTICS_VERSION='8.3.231'
ASSET_ROOT=Path('.cache/matching_v3')


def offline_settings():
    os.environ['YOLO_AUTOINSTALL']='False'
    os.environ['YOLO_OFFLINE']='True'
    os.environ.setdefault('YOLO_CONFIG_DIR',str((ASSET_ROOT/'ultralytics').resolve()))
    import ultralytics
    if ultralytics.__version__!=ULTRALYTICS_VERSION:
        raise ValueError(f'Use ultralytics=={ULTRALYTICS_VERSION}; run scripts/setup_matching_v3.sh')
    from ultralytics import settings
    settings.update({'sync':False,'wandb':False,'mlflow':False,'comet':False,'clearml':False,
                     'neptune':False,'hub':False,'tensorboard':False,'dvc':False})
    return ultralytics.YOLO


def train_sources(manifest, data_root):
    frame=load_manifest(manifest)
    if 'split' not in frame or set(frame.split)!={'train'}:raise ValueError('Detector preparation accepts canonical train only.')
    verify_manifest_files(frame,data_root)
    frame=frame[frame.label==0].copy().sort_values('image_id').reset_index(drop=True)
    if frame.group_id.nunique()<4:raise ValueError('Need >=4 authentic training groups for disjoint inner validation.')
    return frame


def inner_partition(frame,seed):
    groups=sorted(frame.group_id.unique());rng=np.random.default_rng(seed);rng.shuffle(groups)
    val=set(groups[:max(1,round(.10*len(groups)))])
    return frame[~frame.group_id.isin(val)].copy(),frame[frame.group_id.isin(val)].copy()


def graph_image(rng,width,height):
    image=Image.new('RGB',(width,height),'white');d=ImageDraw.Draw(image)
    x0,y0,x1,y1=round(width*.15),round(height*.1),round(width*.95),round(height*.85)
    d.line([(x0,y0),(x0,y1),(x1,y1)],fill='black',width=2)
    for frac in (.25,.5,.75):
        y=round(y0+(y1-y0)*frac);d.line([(x0,y),(x1,y)],fill='#dddddd')
    kind=int(rng.integers(3));color=tuple(map(int,rng.integers(20,180,3)))
    values=rng.uniform(.1,.9,9)
    pts=[(round(x0+(x1-x0)*(i+1)/10),round(y1-(y1-y0)*v)) for i,v in enumerate(values)]
    if kind==0:d.line(pts,fill=color,width=3)
    elif kind==1:
        for x,y in pts:d.ellipse((x-3,y-3,x+3,y+3),fill=color)
    else:
        for x,y in pts:d.rectangle((x-4,y,x+4,y1),fill=color)
    d.text((x0,max(0,y0-12)),'Intensity / time',fill='black')
    return image


def save_yolo(image,boxes,labels,root,partition,index):
    image_path=root/'images'/partition/f'{index:06d}.jpg'
    label_path=root/'labels'/partition/f'{index:06d}.txt'
    image_path.parent.mkdir(parents=True,exist_ok=True);label_path.parent.mkdir(parents=True,exist_ok=True)
    image.save(image_path,quality=95)
    w,h=image.size;rows=[]
    for box,label in zip(boxes,labels):
        x0,y0,x1,y1=box
        if not 0<=x0<x1<=w or not 0<=y0<y1<=h:raise ValueError('Synthetic annotation outside image.')
        rows.append(f'{label} {(x0+x1)/(2*w):.8f} {(y0+y1)/(2*h):.8f} {(x1-x0)/w:.8f} {(y1-y0)/h:.8f}')
    label_path.write_text('\n'.join(rows)+'\n',encoding='utf-8')


def crop_source(row,data_root,rng):
    from .matching_v2 import propose_regions_native
    image=load_rgb(resolve_path(data_root,row.image_path))
    boxes=propose_regions_native(image,{'max_panels':16})
    box=(boxes[1:] or boxes)[int(rng.integers(len(boxes[1:] or boxes)))]
    x0,y0,x1,y1=box
    return Image.fromarray(image[y0:y1,x0:x1])


def panel_sample(rows,data_root,rng,size):
    canvas=Image.new('RGB',(size,size),'white');boxes=[];labels=[];used=[]
    nr,nc=int(rng.integers(1,4)),int(rng.integers(1,4));gap=int(rng.integers(8,21))
    cellw=(size-(nc+1)*gap)//nc;cellh=(size-(nr+1)*gap)//nr
    for y in range(nr):
        for x in range(nc):
            graph=rng.random()<.25
            if graph:tile=graph_image(rng,cellw,cellh);label=1
            else:
                row=rows[int(rng.integers(len(rows)))];tile=crop_source(row,data_root,rng);used.append(row.image_id);label=0
            # Keep native aspect ratio; labels describe pasted visible content.
            tile.thumbnail((cellw,cellh),Image.Resampling.LANCZOS)
            px=gap+x*(cellw+gap)+(cellw-tile.width)//2;py=gap+y*(cellh+gap)+(cellh-tile.height)//2
            canvas.paste(tile,(px,py));boxes.append([px,py,px+tile.width,py+tile.height]);labels.append(label)
    return canvas,boxes,labels,used


def text_sample(rows,data_root,rng,size,font_path):
    from .text_regions import detect_text_regions
    row=rows[int(rng.integers(len(rows)))];image=load_rgb(resolve_path(data_root,row.image_path))
    h,w=image.shape[:2];scale=min(size/w,size/h)
    image=cv2.resize(image,(max(1,round(w*scale)),max(1,round(h*scale))))
    # Detect before adding exact synthetic text; preserve existing pseudo boxes.
    _,boxes=detect_text_regions(image)
    canvas=Image.new('RGB',(size,size),'white');canvas.paste(Image.fromarray(image),(0,0));d=ImageDraw.Draw(canvas)
    words=['A','B','Control','Treatment','10 um','p < 0.05','Normal','100 kDa','Fig. 2','n = 3']
    for _ in range(int(rng.integers(4,15))):
        font=ImageFont.truetype(str(font_path),size=int(rng.integers(10,31)))
        text=words[int(rng.integers(len(words)))];bb=d.textbbox((0,0),text,font=font)
        tw,th=bb[2]-bb[0],bb[3]-bb[1]
        x=int(rng.integers(2,max(3,size-tw-2)));y=int(rng.integers(2,max(3,size-th-2)))
        box=[x,y,min(size,x+tw+2),min(size,y+th+2)]
        # Covering an existing word would invalidate its pseudo annotation.
        if any(min(box[2],b[2])>max(box[0],b[0]) and min(box[3],b[3])>max(box[1],b[1]) for b in boxes):continue
        if rng.random()<.7:d.rectangle(box,fill='white' if rng.random()<.8 else '#dddddd')
        d.text((x-bb[0],y-bb[1]),text,font=font,fill='black')
        boxes.append(box)
    return canvas,boxes,[0]*len(boxes),[row.image_id]


def prepare_detectors(data_root,manifest,config,output,asset_root=ASSET_ROOT):
    from .text_regions import check_cached_text_model
    check_cached_text_model();font=Path(asset_root)/'Arial.ttf'
    if not font.is_file():raise FileNotFoundError('Run scripts/cache_v3_assets.py on the headnode first.')
    frame=train_sources(manifest,data_root);seed=int(config.get('seed',42));cfg=config['detectors']
    signature={'manifest_sha256':file_hash(manifest),'config':config,'sources':sources(),
               'font_sha256':file_hash(font),'text_teacher':check_cached_text_model(),'schema':3}
    out=guard_directory(output,signature);meta=read_json(out/'metadata.json')
    if meta['complete']:
        verify_dataset(out);print('Verified existing detector data.');return
    partitions=inner_partition(frame,seed);used=[]
    for task in ('panel','text'):
        for p,subset in zip(('train','val'),partitions):
            count=int(cfg[f'{task}_{p}_images']);rows=list(subset.itertuples(index=False))
            for i in range(count):
                # Per-image seed makes an interrupted run reproducible.
                rng=np.random.default_rng(np.random.SeedSequence([seed,task=='text',p=='val',i]))
                sample=panel_sample(rows,data_root,rng,int(cfg['image_size'])) if task=='panel' else text_sample(rows,data_root,rng,int(cfg['image_size']),font)
                image,boxes,labels,ids=sample;save_yolo(image,boxes,labels,out/task,p,i)
                used.extend({'task':task,'partition':p,'index':i,'image_id':image_id} for image_id in ids)
                if (i+1)%100==0:print(f'{task}/{p}: {i+1}/{count}',flush=True)
        dataset={'path':str((out/task).resolve()),'train':'images/train','val':'images/val',
                 'names':{0:'content',1:'graph'} if task=='panel' else {0:'text'}}
        (out/task/'dataset.yaml').write_text(yaml.safe_dump(dataset),encoding='utf-8')
    frame.to_csv(out/'source_train.csv',index=False)
    pd.DataFrame(used).to_csv(out/'source_usage.csv',index=False)
    inventory={str(p.relative_to(out)):file_hash(p) for task in ('panel','text') for p in sorted((out/task).rglob('*')) if p.is_file()}
    write_json(out/'inventory.json',inventory)
    write_json(out/'metadata.json',{'signature':signature,'complete':True,'train_only':True,
        'inner_validation_groups':sorted(partitions[1].group_id.unique()),
        'labels':'weak/synthetic; no human-verified panel or text annotations',
        'inventory_sha256':file_hash(out/'inventory.json'),
        'source_train_sha256':file_hash(out/'source_train.csv'),
        'source_usage_sha256':file_hash(out/'source_usage.csv')})
    verify_dataset(out)


def verify_dataset(output):
    out=Path(output);meta=read_json(out/'metadata.json')
    if not meta.get('complete') or not meta.get('train_only'):raise ValueError('Detector data is incomplete.')
    if file_hash(out/'inventory.json')!=meta['inventory_sha256']:raise ValueError('Changed detector inventory.')
    for name in ('source_train','source_usage'):
        if file_hash(out/(name+'.csv'))!=meta[name+'_sha256']:raise ValueError('Changed synthetic source provenance.')
    for relative,expected in read_json(out/'inventory.json').items():
        if file_hash(out/relative)!=expected:raise ValueError(f'Changed detector data: {relative}')
    usage=pd.read_csv(out/'source_usage.csv',dtype={'image_id':str});frame=load_manifest(out/'source_train.csv')
    if set(frame.split)!={'train'} or not frame.label.eq(0).all():raise ValueError('Synthetic source scope is not authentic train.')
    groups=dict(zip(frame.image_id,frame.group_id))
    if not set(usage.image_id)<=set(groups):raise ValueError('Unknown source in synthetic data.')
    a={groups[x] for x in usage.loc[usage.partition=='train','image_id']}
    b={groups[x] for x in usage.loc[usage.partition=='val','image_id']}
    if a&b:raise ValueError('Synthetic inner train/validation source groups overlap.')
    return meta


def train_detector(task,config,dataset,output,asset_root=ASSET_ROOT,device='0'):
    if task not in ('panel','text'):raise ValueError('Unknown detector.')
    data_meta=verify_dataset(dataset);cfg=config['detectors'];out=Path(output)
    base=Path(asset_root)/cfg[f'{task}_model'];assets=read_json(Path(asset_root)/'assets.json')
    if file_hash(base)!=assets[base.name]['sha256']:raise ValueError('Generic initialization hash changed.')
    signature={'schema':3,'task':task,'config':config,'dataset_metadata_sha256':file_hash(Path(dataset)/'metadata.json'),
               'initialization_sha256':file_hash(base),'sources':sources(),'environment':environment()}
    out=guard_directory(out,signature)
    if (out/'training.json').exists():
        verify_trained(out,task);print(f'Verified completed detector {task}.');return
    # An incomplete YOLO run is never silently restarted or overwritten.
    if (out/'run').exists():raise FileExistsError(f'Incomplete training at {out}; preserve it and choose a new V3_OUT or restore a valid completed model.')
    YOLO=offline_settings();model=YOLO(str(base));start=time.perf_counter()
    # Ultralytics' `time=` dynamically increases epochs and changes the LR
    # schedule. Keep the declared epoch cap; stop at an epoch boundary instead.
    def budget(trainer):
        trainer.stop = trainer.stop or time.perf_counter()-start>=float(cfg['max_hours'])*3600
    model.add_callback('on_train_epoch_end',budget)
    model.train(data=str((Path(dataset)/task/'dataset.yaml').resolve()),device=device,
        epochs=int(cfg[f'{task}_epochs']),time=None,imgsz=int(cfg['image_size']),
        batch=int(cfg['batch']),workers=int(cfg['workers']),patience=int(cfg['patience']),
        optimizer='AdamW',lr0=float(cfg['learning_rate']),lrf=.1,weight_decay=float(cfg['weight_decay']),
        warmup_epochs=1.,warmup_bias_lr=0.,warmup_momentum=.8,
        seed=int(config.get('seed',42)),deterministic=True,amp=False,cache=False,
        mosaic=.2,close_mosaic=3,mixup=0.,copy_paste=0.,degrees=0.,translate=.05,scale=.2,
        fliplr=0. if task=='text' else .5,flipud=0.,hsv_h=.01,hsv_s=.2,hsv_v=.2,
        project=str(out.resolve()),name='run',exist_ok=False,plots=False,save=True,save_period=-1,verbose=False)
    best=out/'run/weights/best.pt'
    if not best.is_file():raise FileNotFoundError('YOLO did not create best.pt.')
    history=pd.read_csv(out/'run/results.csv');history.columns=history.columns.str.strip()
    write_json(out/'training.json',{'signature':signature,'task':task,'complete':True,
        'checkpoint_sha256':file_hash(best),'seconds':time.perf_counter()-start,
        'epochs_completed':len(history),'last_epoch_metrics':{str(k):float(v) for k,v in history.iloc[-1].items()},
        'source_train_sha256':data_meta['signature']['manifest_sha256'],
        'training_scope':'own train-only weak/synthetic labels; generic COCO initialization',
        'synthetic_validation_only':True})
    write_json(out/'metadata.json',{'signature':signature,'complete':True})


def verify_trained(output,task):
    out=Path(output);meta=read_json(out/'training.json');best=out/'run/weights/best.pt'
    if not meta.get('complete') or meta.get('task')!=task or file_hash(best)!=meta['checkpoint_sha256']:
        raise ValueError(f'Own trained {task} detector failed provenance checks: {out}')
    if meta['signature']['sources']!=sources():raise ValueError('Detector source version changed; use the matching code revision.')
    return best,meta


def domain_proxy(crop):
    """Declared visual proxies, not a trained corn/blot semantic classification."""
    gray=cv2.cvtColor(crop,cv2.COLOR_RGB2GRAY);h,w=gray.shape
    if min(h,w)<8:return 'other'
    color=np.mean(np.max(crop,axis=2).astype(float)-np.min(crop,axis=2))
    if max(h,w)/min(h,w)>2.5 and color<12:return 'gray_strip'
    # High periodicity in row/column intensity profiles, excluding flat images.
    for profile in (gray.mean(axis=0),gray.mean(axis=1)):
        profile=profile-profile.mean()
        if profile.std()<8:continue
        power=np.abs(np.fft.rfft(profile))**2
        if len(power)>8 and power[3:].max()/max(1,power[1:].sum())>.35:return 'repetitive'
    return 'other'


class LayoutPredictor:
    def __init__(self,panel_dir,text_dir,config,device='0'):
        YOLO=offline_settings();panel,pm=verify_trained(panel_dir,'panel');text,tm=verify_trained(text_dir,'text')
        if pm['signature']['config']!=config or tm['signature']['config']!=config:raise ValueError('Detector training configuration differs from this experiment.')
        self.panel,self.text=YOLO(str(panel)),YOLO(str(text));self.cfg=config['detectors'];self.device=device
        if pm['source_train_sha256']!=tm['source_train_sha256']:raise ValueError('Panel/text detector training manifests disagree.')
        self.provenance={'panel':file_hash(panel),'text':file_hash(text),'train_manifest':pm['source_train_sha256']}

    def __call__(self,image):
        h,w=image.shape[:2];bgr=cv2.cvtColor(image,cv2.COLOR_RGB2BGR);cfg=self.cfg
        result={'panels':[],'graphs':[],'text':[],'domain_proxies':[]}
        def boxes(model,size,confidence):
            prediction=model.predict(source=bgr,imgsz=int(size),conf=float(confidence),iou=.5,
                max_det=200,device=self.device,verbose=False,save=False)[0].boxes
            for box,cls,conf in zip(prediction.xyxy.cpu().numpy(),prediction.cls.cpu().numpy(),prediction.conf.cpu().numpy()):
                x0,y0=np.floor(box[:2]).astype(int);x1,y1=np.ceil(box[2:]).astype(int)
                xy=[max(0,int(x0)),max(0,int(y0)),min(w,int(x1)),min(h,int(y1))]
                if xy[2]>xy[0] and xy[3]>xy[1]:yield xy,int(cls),float(conf)
        for box,cls,conf in boxes(self.panel,cfg['image_size'],cfg['panel_confidence']):
            if cls==0:result['panels'].append(box)
            elif cls==1 and conf>=cfg['graph_confidence']:result['graphs'].append(box)
        for size in cfg['text_sizes']:
            for box,_,_ in boxes(self.text,size,cfg['text_confidence']):
                pad=int(cfg['text_padding']);x0,y0,x1,y1=box
                result['text'].append([max(0,x0-pad),max(0,y0-pad),min(w,x1+pad),min(h,y1+pad)])
        result['text']=[list(box) for box in sorted(set(map(tuple,result['text'])))]
        for box in result['panels'] or [[0,0,w,h]]:
            x0,y0,x1,y1=box;result['domain_proxies'].append({'box':box,'proxy':domain_proxy(image[y0:y1,x0:x1])})
        result['empty_panel_fallback']=not bool(result['panels'])
        return result
