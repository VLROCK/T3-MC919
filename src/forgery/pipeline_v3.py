"""Train/layout/match/analyze CLI. Canonical test is never read by development."""
from __future__ import annotations
import argparse
from pathlib import Path
import time

import cv2
import numpy as np
import pandas as pd

from .cli import read_config, file_hash, write_json
from .data import load_rgb, resolve_path, verify_manifest_files, load_instance_masks
from .metrics import OfficialEvaluator, encode_masks, validate_annotation
from .matching_v3 import (Cluster, VARIANTS, extract_features, geometry, masks_from_clusters,
                          configuration, valid_mask)
from .v3_artifacts import (digest, sources, environment, read_json, guard_directory,
                           checked_record)


def datasets(data_root,split_dir,output):
    out=Path(output)
    return [('val',Path(data_root),Path(split_dir)/'val.csv'),
            ('supplemental',Path(data_root),out/'controls/supplemental/diagnostic.csv'),
            ('negative_control',out/'controls/negative_control',out/'controls/negative_control/diagnostic.csv')]


def development_frame(manifest,root):
    from .v2_evidence import guarded_frame
    frame=guarded_frame(manifest,root,allow_diagnostic=True)
    if set(frame.split) not in ({'val'},{'diagnostic'}):raise ValueError('V3 development accepts validation or sealed diagnostics only.')
    verify_manifest_files(frame,root)
    return frame


def prepare(args):
    from .detectors_v3 import prepare_detectors
    from .supplemental import prepare_supplemental
    from .v2_controls import prepare_controls
    prepare_supplemental(args.data_root,args.split_dir,args.output_dir/'controls/supplemental')
    prepare_controls(args.data_root,args.split_dir/'val.csv',args.output_dir/'controls/negative_control')
    prepare_detectors(args.data_root,args.split_dir/'train.csv',read_config(args.config),args.output_dir/'detector_data')


def cache_layouts(args):
    from .detectors_v3 import LayoutPredictor
    config=read_config(args.config)
    predictor=LayoutPredictor(args.output_dir/'detectors/panel',args.output_dir/'detectors/text',config,args.device)
    for name,root,manifest in datasets(args.data_root,args.split_dir,args.output_dir):
        frame=development_frame(manifest,root)
        signature={'schema':3,'kind':'layout','manifest':file_hash(manifest),'config':config,
                   'sources':sources(),'models':predictor.provenance,'environment':environment()}
        out=guard_directory(args.output_dir/'layouts'/name,signature);sid=digest(signature)
        old_entries=read_json(out/'metadata.json').get('entries',{})
        for i,row in enumerate(frame.itertuples(index=False)):
            path=out/(digest(row.image_id)+'.json')
            if path.name in old_entries and file_hash(path)!=old_entries[path.name]:raise ValueError('Completed layout record changed.')
            record=checked_record(path,sid)
            if record is None:
                start=time.perf_counter();image=load_rgb(resolve_path(root,row.image_path))
                if image.shape[:2]!=(row.height,row.width):raise ValueError('Native image geometry changed.')
                layout=predictor(image)
                write_json(path,{'signature':sid,'image_id':row.image_id,'layout':layout,
                                 'seconds':time.perf_counter()-start})
            if (i+1)%20==0 or i+1==len(frame):print(f'Layout {name}: {i+1}/{len(frame)}',flush=True)
        inventory={digest(row.image_id)+'.json':file_hash(out/(digest(row.image_id)+'.json')) for row in frame.itertuples(index=False)}
        write_json(out/'metadata.json',{'signature':signature,'complete':True,'entries':inventory})


def save_clusters(path,branches):
    arrays={}
    for name,records in branches.items():
        offsets=np.cumsum([0]+[len(r.source) for r in records]).astype(np.int64)
        arrays[name+'_offsets']=offsets
        arrays[name+'_source']=np.concatenate([r.source for r in records]).astype(np.float32) if records else np.empty((0,2),np.float32)
        arrays[name+'_target']=np.concatenate([r.target for r in records]).astype(np.float32) if records else np.empty((0,2),np.float32)
        arrays[name+'_matrix']=np.stack([r.matrix for r in records]) if records else np.empty((0,2,3))
        arrays[name+'_phase']=np.array([r.phase for r in records],dtype='U8')
    path=Path(path);temporary=path.with_suffix('.npz.tmp')
    with temporary.open('wb') as stream:np.savez_compressed(stream,**arrays)
    temporary.replace(path)


def load_clusters(path):
    result={}
    with np.load(path,allow_pickle=False) as data:
        for name in ('main','no_panels','no_text'):
            offsets=data[name+'_offsets'];a=data[name+'_source'];b=data[name+'_target'];m=data[name+'_matrix'];p=data[name+'_phase']
            if (offsets.ndim!=1 or len(offsets)!=len(m)+1 or offsets[0]!=0 or offsets[-1]!=len(a)
                or np.any(np.diff(offsets)<4) or a.shape!=b.shape or a.ndim!=2 or a.shape[1]!=2
                or m.shape!=(len(p),2,3) or not all(np.isfinite(v).all() for v in (a,b,m))):
                raise ValueError('Invalid cached geometry.')
            result[name]=[Cluster(a[lo:hi],b[lo:hi],matrix,str(phase)) for lo,hi,matrix,phase in zip(offsets[:-1],offsets[1:],m,p)]
    return result


def layout_metadata(output,name,manifest,config):
    out=Path(output)/'layouts'/name;meta=read_json(out/'metadata.json');s=meta['signature']
    if not meta.get('complete') or s['manifest']!=file_hash(manifest) or s['config']!=config or s['sources']!=sources():
        raise ValueError('Layout cache incomplete or stale.')
    return out,meta


def shard_signature(config,ds,shards,index):
    return {'schema':3,'kind':'geometry','config':config,'sources':sources(),'environment':environment(),
            'shards':shards,'shard_index':index,
            'datasets':{name:{'manifest':file_hash(manifest),'layout':file_hash(layout/'metadata.json')}
                        for name,_,manifest,_,layout,_ in ds}}


def cache_matches(args):
    if args.shards<1 or not 0<=args.shard<args.shards:raise ValueError('Invalid shard count/index.')
    config=read_config(args.config);configuration(config);ds=[]
    for name,root,manifest in datasets(args.data_root,args.split_dir,args.output_dir):
        frame=development_frame(manifest,root);layout,meta=layout_metadata(args.output_dir,name,manifest,config)
        ds.append((name,root,manifest,frame,layout,meta))
    signature=shard_signature(config,ds,args.shards,args.shard)
    out=guard_directory(args.output_dir/'geometry'/f'shard_{args.shard:03d}',signature);sid=digest(signature)
    old_entries=read_json(out/'metadata.json').get('entries',{})
    entries=[];total=0
    for name,root,manifest,frame,layout_dir,meta in ds:
        layout_sid=digest(meta['signature'])
        for row in frame.itertuples(index=False):
            position=total;total+=1
            if position%args.shards!=args.shard:continue
            key=name+'_'+digest(row.image_id);info=out/(key+'.json');packed=out/(key+'.npz')
            layout_path=layout_dir/(digest(row.image_id)+'.json')
            if file_hash(layout_path)!=meta['entries'][layout_path.name]:raise ValueError('Layout record changed.')
            layout=checked_record(layout_path,layout_sid)['layout']
            old=checked_record(info,sid)
            if old:
                if info.name in old_entries and file_hash(info)!=old_entries[info.name]:raise ValueError('Completed geometry record changed.')
                if file_hash(packed)!=old['npz_sha256']:raise ValueError('Geometry NPZ checksum mismatch.')
            else:
                start=time.perf_counter();image=load_rgb(resolve_path(root,row.image_path))
                points,desc,extraction=extract_features(image,config);branches={};diagnostics={}
                for branch in ('main','no_panels','no_text'):
                    branches[branch],diagnostics[branch]=geometry(points,desc,image.shape[:2],layout,config,branch)
                save_clusters(packed,branches)
                write_json(info,{'signature':sid,'image_id':row.image_id,'dataset':name,'shape':[row.height,row.width],
                    'layout':layout,'extraction':extraction,'diagnostics':diagnostics,
                    'seconds':time.perf_counter()-start,'npz_sha256':file_hash(packed),'npz':packed.name})
                print(f'SIFT shard {args.shard}: {name}/{row.image_id} | {time.perf_counter()-start:.1f}s',flush=True)
            entries.append(info.name)
    write_json(out/'metadata.json',{'signature':signature,'complete':True,
                                   'entries':{p:file_hash(out/p) for p in entries}})


def gather(args,config):
    ds=[]
    for name,root,manifest in datasets(args.data_root,args.split_dir,args.output_dir):
        frame=development_frame(manifest,root);layout,meta=layout_metadata(args.output_dir,name,manifest,config)
        ds.append((name,root,manifest,frame,layout,meta))
    shards=sorted((args.output_dir/'geometry').glob('shard_*'));records={name:{} for name,*_ in ds}
    if not shards:raise FileNotFoundError('No V3 geometry shards.')
    for index,shard in enumerate(shards):
        meta=read_json(shard/'metadata.json')
        if meta.get('signature')!=shard_signature(config,ds,len(shards),index) or not meta.get('complete'):
            raise ValueError(f'Incomplete or stale shard: {shard}')
        for relative,expected in meta['entries'].items():
            path=shard/relative
            if file_hash(path)!=expected:raise ValueError('Changed geometry record.')
            record=read_json(path);packed=shard/record['npz']
            if file_hash(packed)!=record['npz_sha256']:raise ValueError('Changed NPZ geometry.')
            target=records[record['dataset']]
            if record['image_id'] in target:raise ValueError('Duplicate image across shards.')
            target[record['image_id']]=(record,packed)
    for name,_,_,frame,_,_ in ds:
        if set(records[name])!=set(frame.image_id):raise ValueError(f'Incomplete predictions for {name}.')
    return ds,records


def localization_rows(frame,root,predictions,evaluator):
    per=[]
    for row in frame.itertuples(index=False):
        shape=(row.height,row.width);pred=validate_annotation(predictions[row.image_id],shape,evaluator.official)
        gt=load_instance_masks(resolve_path(root,row.mask_path),*shape) if row.label else []
        a=np.logical_or.reduce(pred) if pred else np.zeros(shape,bool)
        b=np.logical_or.reduce(gt) if gt else np.zeros(shape,bool)
        inter=int((a&b).sum());union=int((a|b).sum());den=int(a.sum()+b.sum())
        per.append({'image_id':row.image_id,'group_id':row.group_id,'n_pred':len(pred),'n_gt':len(gt),
                    'pred_area_fraction':float(a.mean()),'gt_area_fraction':float(b.mean()),
                    'union_dice':2*inter/den if den else 1.,'union_iou':inter/union if union else 1.,
                    'detected_zero_overlap':bool(row.label and pred and inter==0)})
    return pd.DataFrame(per)


def bootstrap_delta(frame,a,b,seed=42):
    """Paired group bootstrap; descriptive because validation selected variants."""
    values=pd.DataFrame({'group':frame.group_id,'delta':np.array(a)-np.array(b)})
    sums=values.groupby('group').delta.agg(['sum','count']).to_numpy();rng=np.random.default_rng(seed);means=[]
    for _ in range(1000):
        sample=sums[rng.integers(len(sums),size=len(sums))];means.append(sample[:,0].sum()/sample[:,1].sum())
    return {'delta':float(np.mean(np.array(a)-np.array(b))),
            'descriptive_95_interval':list(map(float,np.quantile(means,[.025,.975]))),'groups':len(sums)}


def gallery(frame,root,predictions,per_image,output):
    from PIL import Image,ImageDraw
    # Deterministic worst forged cases + a few authentic false positives.
    per=per_image.sort_values(['label','score','image_id'],ascending=[False,True,True])
    chosen=per[per.label==1].head(8).image_id.tolist()+per[(per.label==0)&(per.predicted_label==1)].head(4).image_id.tolist()
    for i,image_id in enumerate(chosen):
        row=frame.set_index('image_id').loc[image_id];image=load_rgb(resolve_path(root,row.image_path));shape=image.shape[:2]
        pred=validate_annotation(predictions[image_id],shape);gt=load_instance_masks(resolve_path(root,row.mask_path),*shape) if row.label else []
        panels=[]
        for title,masks in [('Imagem',[]),('GT (verde)',gt),('Predicao (vermelho)',pred)]:
            overlay=image.copy()
            if masks:
                union=np.logical_or.reduce(masks);color=np.array([0,255,0] if title.startswith('GT') else [255,0,0])
                overlay[union]=(.5*overlay[union]+.5*color).astype(np.uint8)
            tile=Image.fromarray(overlay);tile.thumbnail((380,380));canvas=Image.new('RGB',(400,420),'white')
            canvas.paste(tile,((400-tile.width)//2,30));ImageDraw.Draw(canvas).text((8,8),title,fill='black');panels.append(canvas)
        figure=Image.new('RGB',(1200,450),'white')
        for j,tile in enumerate(panels):figure.paste(tile,(j*400,25))
        ImageDraw.Draw(figure).text((8,5),str(image_id),fill='black')
        target=Path(output)/f'{i:02d}_{digest(image_id)[:12]}.png';target.parent.mkdir(parents=True,exist_ok=True);figure.save(target)


def analyze(args):
    config=read_config(args.config);ds,records=gather(args,config);reports=args.output_dir/'reports';reports.mkdir(parents=True,exist_ok=True)
    write_json(reports/'complete.json',{'complete':False})
    summaries=[];selection=None;val_scores={};all_diagnostics=[]
    for name,root,manifest,frame,_,_ in ds:
        evaluator=OfficialEvaluator(frame,root);predictions={v:{} for v in VARIANTS}
        for row in frame.itertuples(index=False):
            record,path=records[name][row.image_id];branches=load_clusters(path)
            for variant in VARIANTS:
                branch=variant if variant in ('no_panels','no_text') else 'main'
                masks,diag=masks_from_clusters(branches[branch],(row.height,row.width),record['layout'],config,variant)
                predictions[variant][row.image_id]=encode_masks(masks,(row.height,row.width),evaluator.official)
            allowed=valid_mask(record['layout'],(row.height,row.width))
            all_diagnostics.append({'dataset':name,'image_id':row.image_id,'seconds_matching':record['seconds'],
                'n_features':record['extraction']['n_features'],'feature_cap':record['extraction'].get('feature_cap_reached',False),
                'allowed_fraction':float(allowed.mean()),'empty_panels':record['layout']['empty_panel_fallback'],
                **record['diagnostics']['main']})
        for variant in VARIANTS:
            metric=evaluator.score(predictions[variant]);per=pd.DataFrame(metric.pop('per_image'))
            loc=localization_rows(frame,root,predictions[variant],evaluator);per=per.merge(loc,on='image_id',validate='one_to_one')
            if not (frame.label==0).any():metric['authentic_false_positive_rate']=None
            forged=per[per.label==1];metric.update({'dataset':name,'variant':variant,
                'union_dice_forged':float(forged.union_dice.mean()) if len(forged) else None,
                'detected_zero_overlap':int(per.detected_zero_overlap.sum()),
                'diagnostic_only':name!='val','selection_allowed':name=='val'})
            summaries.append(metric);per.to_csv(reports/f'{name}_{variant}_per_image.csv',index=False)
            pd.DataFrame(list(predictions[variant].items()),columns=['image_id','annotation']).to_csv(reports/f'{name}_{variant}_predictions.csv',index=False)
            if name=='val':val_scores[variant]=per.set_index('image_id').loc[frame.image_id,'score'].tolist()
        if name=='val':
            best=max(VARIANTS,key=lambda v:(np.mean(val_scores[v]),v=='main'))
            selection={'schema':3,'variant':best,'config':config,'sources':sources(),
                       'validation_S':float(np.mean(val_scores[best])),'n_candidates':len(VARIANTS),
                       'validation_manifest_sha256':file_hash(manifest),
                       'models':read_json(args.output_dir/'layouts/val/metadata.json')['signature']['models'],
                       'selection':'maximum official S on canonical validation only; six fixed ablations',
                       'holdout_evaluated':False,'diagnostics_used_for_selection':False}
            write_json(reports/'selected.json',selection)
        chosen=selection['variant']
        selected_per=pd.read_csv(reports/f'{name}_{chosen}_per_image.csv')
        gallery(frame,root,predictions[chosen],selected_per,reports/'gallery'/name)
    pd.DataFrame([{k:v for k,v in s.items() if not isinstance(v,(dict,list))} for s in summaries]).to_csv(reports/'summary.csv',index=False)
    pd.DataFrame(all_diagnostics).to_csv(reports/'matching_diagnostics.csv',index=False)
    runtime={}
    for name,_,_,frame,layout_dir,_ in ds:
        diagnostics=[d for d in all_diagnostics if d['dataset']==name]
        times=[d['seconds_matching'] for d in diagnostics]
        layout_times=[read_json(layout_dir/(digest(row.image_id)+'.json'))['seconds'] for row in frame.itertuples(index=False)]
        runtime[name]={'n_images':len(frame),'matching_three_branches_seconds':float(sum(times)),
            'matching_p50_seconds':float(np.median(times)),'matching_p95_seconds':float(np.quantile(times,.95)),
            'layout_seconds':float(sum(layout_times)),
            'feature_cap_fraction':float(np.mean([d['feature_cap'] for d in diagnostics])),
            'empty_panels_fraction':float(np.mean([d['empty_panels'] for d in diagnostics])),
            'matching_note':'Includes SIFT once + three matching ablations; mask postprocessing/scoring excluded. Not a Kaggle runtime estimate.'}
    write_json(reports/'runtime.json',runtime)
    previous=Path('results/mask_study_v1');reference=previous/'review/representative_comparison.csv'
    seal=previous/'study/analysis/val/vit/complete.json'
    comparison=[]
    if reference.is_file() and seal.is_file():
        old=read_json(seal)
        # The previous study is a reference only when it used exactly our val CSV.
        if old.get('signature',{}).get('signature',{}).get('manifest_sha256')==selection['validation_manifest_sha256']:
            baseline=pd.read_csv(reference)
            for row in baseline.to_dict('records'):
                comparison.append({'method':row['method'],'val_S':row['val_S'],
                    'val_oF1_all_forged':row['val_oF1_all_forged'],
                    'supplemental_oF1_all_forged':row['supplemental_oF1_all_forged'],'source':'previous mask study'})
    for variant in VARIANTS:
        v=next(s for s in summaries if s['dataset']=='val' and s['variant']==variant)
        sup=next((s for s in summaries if s['dataset']=='supplemental' and s['variant']==variant),{})
        comparison.append({'method':'V3 '+variant,'val_S':v['S'],'val_oF1_all_forged':v['oF1_all_forged'],
            'supplemental_oF1_all_forged':sup.get('oF1_all_forged'),'source':'V3; six fixed validation ablations'})
    pd.DataFrame(comparison).to_csv(reports/'comparison_previous.csv',index=False)
    contrasts={v:bootstrap_delta(ds[0][3],val_scores['main'],val_scores[v]) for v in VARIANTS if v!='main'}
    write_json(reports/'summary.json',{'experiments':summaries,'main_minus_ablation':contrasts,
        'sources':sources(),'environment':environment(),'selected':selection,'holdout_evaluated':False,
        'interval_warning':'Descriptive paired group bootstrap on reused validation, not an independent generalization guarantee.',
        'comparison_warning':'Supplemental is forged-only; compare oF1_all_forged, not overall S of a mixed validation.'})
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    for ax,dataset in zip(axes,('val','supplemental')):
        rows=[s for s in summaries if s['dataset']==dataset]
        if rows:
            ax.barh([s['variant'] for s in rows],[s['oF1_all_forged'] or 0 for s in rows]);ax.set_xlim(0,1)
        ax.set_title(dataset+' — oF1 nas imagens falsas');ax.set_xlabel('Localização, incluindo falsos negativos')
    fig.tight_layout();fig.savefig(reports/'localization_ablations.png',dpi=150);plt.close(fig)
    write_json(reports/'complete.json',{'complete':True,'sources':sources(),'selected_sha256':file_hash(reports/'selected.json'),
        'summary_sha256':file_hash(reports/'summary.json'),'holdout_evaluated':False})
    print(pd.DataFrame(summaries)[['dataset','variant','S','accuracy','recall','oF1_all_forged']].to_string(index=False))


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['prepare','train-panel','train-text','layouts','match','analyze'])
    p.add_argument('--data-root',type=Path,default=Path('data/raw'));p.add_argument('--split-dir',type=Path,default=Path('splits'))
    p.add_argument('--config',type=Path,default=Path('configs/matching_v3.yaml'))
    p.add_argument('--output-dir',type=Path,default=Path('outputs/matching_v3'))
    p.add_argument('--device',default='0');p.add_argument('--threads',type=int,default=4)
    p.add_argument('--shards',type=int,default=7);p.add_argument('--shard',type=int,default=0)
    args=p.parse_args(argv)
    if args.threads<1:raise ValueError('Positive threads required.')
    cv2.setNumThreads(args.threads)
    if args.stage.startswith('train-'):
        import torch
        torch.set_num_threads(args.threads)
        from .detectors_v3 import train_detector
        task=args.stage.removeprefix('train-')
        train_detector(task,read_config(args.config),args.output_dir/'detector_data',args.output_dir/'detectors'/task,device=args.device)
    else:{'prepare':prepare,'layouts':cache_layouts,'match':cache_matches,'analyze':analyze}[args.stage](args)


if __name__=='__main__':main()
