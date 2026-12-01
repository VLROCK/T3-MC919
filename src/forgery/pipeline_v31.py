"""CPU-only repair experiment, reading V3 layouts without rewriting V3 artifacts."""
from __future__ import annotations
import argparse
import hashlib
from pathlib import Path
import time
import cv2
import numpy as np
import pandas as pd

from .cli import read_config,file_hash,write_json
from .data import load_manifest,load_rgb,resolve_path,verify_manifest_files
from .metrics import OfficialEvaluator,encode_masks
from . import pipeline_v3 as previous
from . import matching_v3 as geometry_v3
from . import matching_v31 as matching
from .v3_artifacts import read_json,digest,guard_directory,checked_record,environment,sources as sources_v3
from .v2_evidence import guarded_frame


def implementation():
    root=Path(__file__).parent
    return {**{'v3/'+k:v for k,v in sources_v3().items()},
            **{name:file_hash(root/name) for name in ('matching_v31.py','pipeline_v31.py')}}


def verify_parent_sources(recorded):
    actual=sources_v3()
    if set(actual)!=set(recorded):raise ValueError('V3 source inventory changed.')
    for name,expected in recorded.items():
        if actual[name]==expected:continue
        # The metadata JSON may have been created with Windows CRLF. Source
        # code and the official evaluator itself still require exact bytes.
        if name=='metric/provenance.json':
            path=Path(__file__).resolve().parents[2]/'vendor/metric/provenance.json'
            if hashlib.sha256(path.read_bytes().replace(b'\r\n',b'\n')).hexdigest()==expected:continue
        raise ValueError(f'V3 source changed: {name}. Restore its recorded revision before reusing layouts.')


def parent_selection(args):
    parent=args.source_dir;chosen=read_json(parent/'reports/selected.json');seal=read_json(parent/'reports/complete.json')
    if not seal.get('complete') or file_hash(parent/'reports/selected.json')!=seal['selected_sha256']:
        raise ValueError('V3 analysis/selection is incomplete or changed.')
    if file_hash(parent/'reports/summary.json')!=seal['summary_sha256']:raise ValueError('V3 summary changed.')
    verify_parent_sources(chosen['sources'])
    if chosen['sources']!=seal['sources']:raise ValueError('V3 seals disagree.')
    if chosen['validation_manifest_sha256']!=file_hash(args.split_dir/'val.csv'):
        raise ValueError('Canonical validation manifest differs from the V3 run.')
    if chosen['models']['train_manifest']!=file_hash(args.split_dir/'train.csv'):
        raise ValueError('Canonical training manifest differs from detector training.')
    return chosen


def source_context(args,check_records=False):
    parent=args.source_dir;chosen=parent_selection(args)
    experiment=read_config(args.config);cfg=matching.configuration(experiment,chosen['config']);ds=[]
    for name,root,manifest in previous.datasets(args.data_root,args.split_dir,parent):
        frame=guarded_frame(manifest,None,allow_diagnostic=True)
        if set(frame.split) not in ({'val'},{'diagnostic'}):raise ValueError('V3.1 refuses training/test rows in development scoring.')
        layout_dir=parent/'layouts'/name;meta=read_json(layout_dir/'metadata.json');signature=meta['signature']
        if (not meta.get('complete') or signature.get('manifest')!=file_hash(manifest)
            or signature.get('config')!=chosen['config'] or signature.get('sources')!=chosen['sources']
            or signature.get('models')!=chosen['models']):raise ValueError(f'Stale V3 layouts: {name}')
        expected={digest(str(image_id))+'.json' for image_id in frame.image_id}
        if set(meta.get('entries',{}))!=expected:raise ValueError(f'Missing/extra V3 layout records: {name}')
        if check_records:
            for relative,sha in meta['entries'].items():
                if file_hash(layout_dir/relative)!=sha:raise ValueError(f'Changed V3 layout: {relative}')
        ds.append((name,Path(root),Path(manifest),frame,layout_dir,meta))
    return chosen,experiment,cfg,ds


def layout_record(directory,meta,row):
    path=directory/(digest(str(row.image_id))+'.json')
    if file_hash(path)!=meta['entries'][path.name]:raise ValueError('Changed V3 layout record.')
    record=checked_record(path,digest(meta['signature']))
    if record['image_id']!=str(row.image_id):raise ValueError('Layout/image identity mismatch.')
    geometry_v3.valid_mask(record['layout'],(int(row.height),int(row.width)))
    return record['layout']


def preflight(args):
    chosen,experiment,cfg,ds=source_context(args,check_records=True)
    for name in ('train','val','test'):
        frame=load_manifest(args.split_dir/(name+'.csv'))
        if set(frame.split)!={name}:raise ValueError('Canonical partitions changed.')
    print('V3.1 preflight OK: complete V3 layouts/models provenance verified; no detector weights loaded.')
    print('Fixed policies:',', '.join(matching.VARIANTS))
    print('No GPU allocation, neural inference, retraining or canonical test evaluation.')


def save_records(path,branches):
    arrays={}
    for name,records in branches.items():
        arrays[name+'_offsets']=np.cumsum([0]+[len(r.source) for r in records]).astype(np.int64)
        for endpoint in ('source','target'):
            arrays[name+'_'+endpoint]=np.concatenate([getattr(r,endpoint) for r in records]).astype(np.float32) if records else np.empty((0,2),np.float32)
        arrays[name+'_matrix']=np.stack([r.matrix for r in records]) if records else np.empty((0,2,3))
        arrays[name+'_phase']=np.array([r.phase for r in records],dtype='U8')
    path=Path(path);temporary=path.with_suffix('.npz.tmp')
    with temporary.open('wb') as stream:np.savez_compressed(stream,**arrays)
    temporary.replace(path)


def load_records(path):
    result={}
    with np.load(path,allow_pickle=False) as data:
        for name in matching.POLICIES:
            off=data[name+'_offsets'];a=data[name+'_source'];b=data[name+'_target'];m=data[name+'_matrix'];p=data[name+'_phase']
            if (off.ndim!=1 or len(off)!=len(m)+1 or off[0]!=0 or off[-1]!=len(a) or np.any(np.diff(off)<4)
                or a.shape!=b.shape or a.ndim!=2 or a.shape[1]!=2 or m.shape!=(len(p),2,3)
                or not set(p)<= {'global','local'} or not all(np.isfinite(x).all() for x in (a,b,m))):raise ValueError('Invalid V3.1 geometry.')
            result[name]=[geometry_v3.Cluster(a[lo:hi],b[lo:hi],matrix,str(phase)) for lo,hi,matrix,phase in zip(off[:-1],off[1:],m,p)]
    return result


def signature(args,chosen,experiment,cfg,ds,shard):
    return {'schema':31,'source_selection_sha256':file_hash(args.source_dir/'reports/selected.json'),
        'source_models':chosen['models'],'experiment':experiment,'effective_matching':cfg,'sources':implementation(),
        'environment':environment(),'shards':args.shards,'shard':shard,
        'datasets':{name:{'manifest_sha256':file_hash(manifest),'layouts_metadata_sha256':file_hash(layout/'metadata.json')}
                    for name,_,manifest,_,layout,_ in ds}}


def verify_rows(frame,root):
    if frame.empty:return
    verify_manifest_files(frame,root)
    if 'provided_mask_path' in frame:
        for row in frame.itertuples(index=False):
            if file_hash(resolve_path(root,row.provided_mask_path))!=row.provided_mask_sha256:
                raise ValueError('Supplied diagnostic mask bytes changed.')


def cache(args):
    if args.shards<1 or not 0<=args.shard<args.shards:raise ValueError('Invalid shard index/count.')
    chosen,experiment,cfg,ds=source_context(args)
    expected=signature(args,chosen,experiment,cfg,ds,args.shard)
    out=guard_directory(args.output_dir/'geometry'/f'shard_{args.shard:03d}',expected);sid=digest(expected)
    old_entries=read_json(out/'metadata.json').get('entries',{});entries=[];offset=0
    for name,root,manifest,frame,layout_dir,meta in ds:
        selected=frame.iloc[(offset+np.arange(len(frame)))%args.shards==args.shard];offset+=len(frame)
        verify_rows(selected,root)
        for row in selected.itertuples(index=False):
            key=name+'_'+digest(str(row.image_id));info=out/(key+'.json');packed=out/(key+'.npz')
            if info.name in old_entries and file_hash(info)!=old_entries[info.name]:raise ValueError('Completed V3.1 record changed.')
            old=checked_record(info,sid)
            if old:
                if file_hash(packed)!=old['npz_sha256']:raise ValueError('V3.1 NPZ changed.')
            else:
                layout=layout_record(layout_dir,meta,row);start=time.perf_counter();image=load_rgb(resolve_path(root,row.image_path))
                if image.shape[:2]!=(row.height,row.width):raise ValueError('Native geometry changed.')
                points,descriptors,extraction=geometry_v3.extract_features(image,cfg)
                branches,diagnostics=matching.evidence(points,descriptors,image.shape[:2],layout,cfg)
                save_records(packed,branches)
                write_json(info,{'signature':sid,'dataset':name,'image_id':str(row.image_id),'shape':[row.height,row.width],
                    'layout':layout,'extraction':extraction,'policies':diagnostics,'seconds':time.perf_counter()-start,
                    'npz':packed.name,'npz_sha256':file_hash(packed)})
                print(f'V3.1 shard {args.shard}: {name}/{row.image_id} | {time.perf_counter()-start:.1f}s',flush=True)
            entries.append(info.name)
    write_json(out/'metadata.json',{'signature':expected,'complete':True,'entries':{p:file_hash(out/p) for p in entries}})


def gather(args):
    chosen,experiment,cfg,ds=source_context(args);shards=sorted((args.output_dir/'geometry').glob('shard_*'))
    if len(shards)!=args.shards:raise ValueError('Missing/extra V3.1 shards.')
    records={name:{} for name,*_ in ds}
    for index,shard in enumerate(shards):
        meta=read_json(shard/'metadata.json')
        if shard.name!=f'shard_{index:03d}' or not meta.get('complete') or meta['signature']!=signature(args,chosen,experiment,cfg,ds,index):
            raise ValueError(f'Stale/incomplete V3.1 shard: {shard}')
        for relative,sha in meta['entries'].items():
            path=shard/relative
            if file_hash(path)!=sha:raise ValueError('V3.1 record checksum mismatch.')
            record=read_json(path);packed=shard/record['npz']
            if file_hash(packed)!=record['npz_sha256']:raise ValueError('V3.1 NPZ checksum mismatch.')
            target=records[record['dataset']]
            if record['image_id'] in target:raise ValueError('Duplicate V3.1 image across shards.')
            target[record['image_id']]=(record,packed)
    for name,root,manifest,frame,_,_ in ds:
        if set(records[name])!=set(frame.image_id):raise ValueError(f'Incomplete V3.1 dataset: {name}')
        verify_rows(frame,root)
    return chosen,experiment,cfg,ds,records


def pilot_signature(args,chosen,experiment,cfg):
    return {'schema':31,'kind':'train_only_engineering_pilot','train_manifest_sha256':file_hash(args.split_dir/'train.csv'),
        'source_selection_sha256':file_hash(args.source_dir/'reports/selected.json'),'experiment':experiment,
        'effective_matching':cfg,'sources':implementation(),'environment':environment()}


def pilot(args):
    from PIL import Image
    chosen=parent_selection(args);experiment=read_config(args.config);cfg=matching.configuration(experiment,chosen['config'])
    pc=experiment['pilot'];count=int(pc['cases']);size=int(pc['image_size']);patch=int(pc['patch_size'])
    if count<4 or count%2 or not 32<=patch<size/2 or size>768:raise ValueError('Pilot needs even cases>=4 and 32<=patch<image_size/2<=384.')
    frame=load_manifest(args.split_dir/'train.csv')
    if set(frame.split)!={'train'}:raise ValueError('Pilot donors must be canonical train only.')
    pool=frame[frame.label==0].sort_values('image_id').drop_duplicates('group_id').copy()
    pool['order']=[digest([int(pc['seed']),str(image_id)]) for image_id in pool.image_id]
    pool=pool.sort_values('order').head(2*count)
    if len(pool)!=2*count:raise ValueError('Not enough distinct authentic train groups for the pilot.')
    verify_rows(pool,args.data_root);sig=pilot_signature(args,chosen,experiment,cfg)
    out=guard_directory(args.output_dir/'pilot',sig)
    if read_json(out/'metadata.json').get('complete'):
        done=read_json(out/'complete.json')
        if not done.get('passed') or done.get('signature')!=sig:raise ValueError('Prior engineering pilot failed or changed; inspect it before repeating.')
        print('Verified completed train-only pilot.');return
    raw=out/'raw';raw.mkdir(exist_ok=True);rows=[];donors=[];pool=list(pool.itertuples(index=False))
    for i in range(count):
        source,other=pool[2*i:2*i+2]
        image=cv2.resize(load_rgb(resolve_path(args.data_root,source.image_path)),(size,size),interpolation=cv2.INTER_AREA)
        donor=cv2.resize(load_rgb(resolve_path(args.data_root,other.image_path)),(size,size),interpolation=cv2.INTER_AREA)
        # Predefined train-only texture check avoids an all-white engineering
        # fixture. It never receives validation/test images or fraud masks.
        positions=[(x,y) for x in (8,size//4-patch//2,size//2-patch-8) for y in (8,(size-patch)//2,size-patch-8)]
        x,y=max(positions,key=lambda xy:float(image[xy[1]:xy[1]+patch,xy[0]:xy[0]+patch].std()))
        tile=image[y:y+patch,x:x+patch].copy();positive=i%2==0;operation=('translation','reflection','rotation90','scale075')[(i//2)%4]
        if not positive:tile=donor[y:y+patch,x:x+patch].copy()
        if operation=='reflection':tile=tile[:,::-1].copy()
        elif operation=='rotation90':tile=np.rot90(tile).copy()
        elif operation=='scale075':tile=cv2.resize(tile,(round(.75*patch),round(.75*patch)))
        th,tw=tile.shape[:2];dx,dy=size-tw-8,(size-th)//2
        image[dy:dy+th,dx:dx+tw]=tile;mask=np.zeros((size,size),np.uint8)
        if positive:mask[y:y+patch,x:x+patch]=1;mask[dy:dy+th,dx:dx+tw]=1
        image_id=f'train_pilot_{i:03d}';image_path=raw/(image_id+'.png');mask_path=raw/(image_id+'.npy')
        Image.fromarray(image).save(image_path)
        if positive:np.save(mask_path,mask)
        rows.append({'image_id':image_id,'case_id':image_id,'group_id':image_id,'label':int(positive),
            'width':size,'height':size,'image_path':image_path.name,'mask_path':mask_path.name if positive else '',
            'sha256':file_hash(image_path),'mask_sha256':file_hash(mask_path) if positive else '',
            'split':'train_engineering','operation':operation})
        donors.extend({'pilot_image':image_id,'image_id':r.image_id,'group_id':r.group_id,'sha256':r.sha256} for r in (source,other))
    manifest=pd.DataFrame(rows);manifest.to_csv(out/'manifest.csv',index=False);pd.DataFrame(donors).to_csv(out/'donors.csv',index=False)
    pilot_cfg={**cfg,'max_features':int(pc['max_features'])};predictions={v:{} for v in matching.VARIANTS}
    evaluator=OfficialEvaluator(manifest,raw);started=time.perf_counter()
    for row in manifest.itertuples(index=False):
        image=load_rgb(raw/row.image_path);points,descriptors,_=geometry_v3.extract_features(image,pilot_cfg)
        branches,_=matching.evidence(points,descriptors,image.shape[:2],{},pilot_cfg)
        for variant in matching.VARIANTS:
            branch='selective' if variant=='selective_no_merge' else variant
            masks,_=matching.masks(branches[branch],image.shape[:2],{},pilot_cfg,variant)
            predictions[variant][row.image_id]=encode_masks(masks,image.shape[:2],evaluator.official)
        print(f'Train-only pilot: {row.image_id}',flush=True)
    summaries=[];passed=False
    for variant in matching.VARIANTS:
        score=evaluator.score(predictions[variant]);per=pd.DataFrame(score.pop('per_image'))
        good=int(((per.label==1)&(per.score>=.10)).sum())
        if variant=='k5_only':passed=good>=1
        summaries.append({'variant':variant,'engineered_positives_oF1_at_least_010':good,**score})
        per.to_csv(out/(variant+'_per_image.csv'),index=False)
    pd.DataFrame([{k:v for k,v in s.items() if not isinstance(v,(list,dict))} for s in summaries]).to_csv(out/'summary.csv',index=False)
    write_json(out/'complete.json',{'complete':True,'passed':passed,'signature':sig,'seconds':time.perf_counter()-started,
        'selection_allowed':False,'canonical_test_evaluated':False,'experiments':summaries,
        'gate':'k5_only must overlap at least one engineered positive with oF1>=0.10; no hyperparameter selection',
        'scope':'Small deterministic train-only engineering fixture; no estimate of benchmark accuracy.'})
    write_json(out/'metadata.json',{'signature':sig,'complete':True})
    if not passed:raise RuntimeError('Train-only engineering gate failed. Inspect pilot/ before spending the matching allocation.')


def analyze(args):
    chosen,experiment,cfg,ds,records=gather(args)
    gate=read_json(args.output_dir/'pilot/complete.json')
    if not gate.get('passed') or gate['signature']!=pilot_signature(args,chosen,experiment,cfg):raise ValueError('Pilot is missing, stale or failed.')
    out=args.output_dir/'reports';out.mkdir(parents=True,exist_ok=True);write_json(out/'complete.json',{'complete':False})
    summaries=[];comparisons=[];funnel=[];fits=[];per_images={};selected=None
    for name,root,manifest,frame,_,_ in ds:
        evaluator=OfficialEvaluator(frame,root);predictions={v:{} for v in matching.VARIANTS}
        for row in frame.itertuples(index=False):
            record,packed=records[name][row.image_id];branches=load_records(packed)
            for policy in matching.POLICIES:
                info=record['policies'][policy]
                funnel.append({'dataset':name,'image_id':row.image_id,'policy':policy,'label':int(row.label),
                    'n_features':record['extraction']['n_features'],'feature_cap':record['extraction'].get('feature_cap_reached',False),
                    **{k:v for k,v in info.items() if not isinstance(v,(dict,list))},
                    'seconds_all_policies':record['seconds']})
                for number,event in enumerate(info['fits']):fits.append({'dataset':name,'image_id':row.image_id,'policy':policy,'fit':number,**event})
            for variant in matching.VARIANTS:
                branch='selective' if variant=='selective_no_merge' else variant
                masks,post=matching.masks(branches[branch],(row.height,row.width),record['layout'],cfg,variant)
                predictions[variant][row.image_id]=encode_masks(masks,(row.height,row.width),evaluator.official)
        for variant in matching.VARIANTS:
            score=evaluator.score(predictions[variant]);per=pd.DataFrame(score.pop('per_image'))
            loc=previous.localization_rows(frame,root,predictions[variant],evaluator);per=per.merge(loc,on='image_id',validate='one_to_one')
            if not frame.label.eq(0).any():score['authentic_false_positive_rate']=None
            forged=per[per.label==1]
            score.update({'dataset':name,'variant':variant,'oF1_union_dice_forged':float(forged.union_dice.mean()) if len(forged) else None,
                'detected_zero_overlap':int(per.detected_zero_overlap.sum()),'diagnostic_only':name!='val','selection_allowed':name=='val',
                'total_pred_instances':int(per.n_pred.sum()),'total_gt_instances':int(per.n_gt.sum())})
            summaries.append(score);per_images[name,variant]=per
            per.to_csv(out/f'{name}_{variant}_per_image.csv',index=False)
            pd.DataFrame(list(predictions[variant].items()),columns=['image_id','annotation']).to_csv(out/f'{name}_{variant}_predictions.csv',index=False)
        if name=='val':
            # Deterministic fixed order breaks ties toward the smallest change.
            winner=max(matching.VARIANTS,key=lambda v:float(per_images[name,v].score.mean()))
            selected={'schema':31,'variant':winner,'validation_S':float(per_images[name,winner].score.mean()),
                'config':experiment,'effective_matching':cfg,'sources':implementation(),'source_config':chosen['config'],
                'source_models':chosen['models'],'source_selection_sha256':file_hash(args.source_dir/'reports/selected.json'),
                'validation_manifest_sha256':file_hash(manifest),'n_fixed_candidates':len(matching.VARIANTS),
                'selection':'canonical validation official S only; diagnostics never select a policy',
                'holdout_evaluated':False,'retraining_performed':False,'new_neural_inference_performed':False}
            write_json(out/'selected.json',selected)
        previous.gallery(frame,root,predictions[selected['variant']],per_images[name,selected['variant']],out/'gallery'/name)
        reference=pd.read_csv(args.source_dir/'reports'/f'{name}_main_per_image.csv')
        if set(reference.image_id)!=set(frame.image_id):raise ValueError('V3 reference IDs differ.')
        for variant in matching.VARIANTS:
            p=per_images[name,variant];r=reference.set_index('image_id').loc[p.image_id].reset_index()
            if p.group_id.tolist()!=r.group_id.tolist() or p.label.tolist()!=r.label.tolist():raise ValueError('V3 reference groups/labels differ.')
            comparisons.append({'dataset':name,'variant':variant,'reference':'V3 main','reference_S':float(r.score.mean()),
                'candidate_S':float(p.score.mean()),**previous.bootstrap_delta(p,p.score.to_numpy(),r.score.to_numpy())})
        # Established earlier benchmark, if its matching validation seal exists.
        old=Path('results/mask_study_v1/study/analysis')/name/'vit'
        old_available=(old/'complete.json').is_file() and (old/'per_image.csv').is_file()
        if old_available and name=='val':
            old_available=read_json(old/'complete.json')['signature']['signature']['manifest_sha256']==file_hash(manifest)
        if old_available:
            seal=read_json(old/'complete.json')
            if file_hash(old/'per_image.csv')!=seal['per_image_sha256']:raise ValueError('Prior benchmark changed.')
            if name=='val' and seal['signature']['signature']['manifest_sha256']!=file_hash(manifest):raise ValueError('Prior benchmark used another validation.')
            prior=pd.read_csv(old/'per_image.csv');prior=prior[prior.variant=='full_hybrid_advisory']
            for variant in matching.VARIANTS:
                p=per_images[name,variant];r=prior.set_index('image_id').loc[p.image_id].reset_index()
                if p.group_id.tolist()!=r.group_id.tolist() or p.label.tolist()!=r.label.tolist():raise ValueError('Prior benchmark labels/groups differ.')
                comparisons.append({'dataset':name,'variant':variant,'reference':'ViT + geometry advisory','reference_S':float(r.score.mean()),
                    'candidate_S':float(p.score.mean()),**previous.bootstrap_delta(p,p.score.to_numpy(),r.score.to_numpy())})
    pd.DataFrame([{k:v for k,v in s.items() if not isinstance(v,(list,dict))} for s in summaries]).to_csv(out/'summary.csv',index=False)
    pd.DataFrame(comparisons).to_csv(out/'paired_comparisons.csv',index=False)
    pd.DataFrame(funnel).to_csv(out/'matching_funnel.csv',index=False);pd.DataFrame(fits).to_csv(out/'ransac_fits.csv',index=False)
    write_json(out/'summary.json',{'complete':True,'experiments':summaries,'selected':selected,'paired_comparisons':comparisons,
        'canonical_test_evaluated':False,'new_neural_inference_performed':False,'retraining_performed':False,
        'scope':'Four fixed policies; repeated validation selection. Group-bootstrap intervals are descriptive, not selection-adjusted.',
        'sources':implementation(),'environment':environment()})
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for ax,dataset in zip(axes,('val','supplemental')):
        values=[s for s in summaries if s['dataset']==dataset]
        ax.barh([s['variant'] for s in values],[s['oF1_all_forged'] or 0 for s in values]);ax.set_xlim(0,1)
        ax.set_title(dataset+' — oF1 em todas as falsas')
    fig.tight_layout();fig.savefig(out/'comparison.png',dpi=150);plt.close(fig)
    write_json(out/'complete.json',{'complete':True,'selected_sha256':file_hash(out/'selected.json'),
        'summary_sha256':file_hash(out/'summary.json'),'sources':implementation(),'holdout_evaluated':False})
    print(pd.DataFrame(summaries)[['dataset','variant','S','recall','authentic_false_positive_rate','oF1_all_forged']].to_string(index=False))


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=('preflight','pilot','match','analyze'))
    p.add_argument('--source-dir',type=Path,default=Path('outputs/matching_v3'))
    p.add_argument('--output-dir',type=Path,default=Path('outputs/matching_v31'))
    p.add_argument('--config',type=Path,default=Path('configs/matching_v31.yaml'))
    p.add_argument('--data-root',type=Path,default=Path('data/raw'));p.add_argument('--split-dir',type=Path,default=Path('splits'))
    p.add_argument('--shards',type=int,default=7);p.add_argument('--shard',type=int,default=0);p.add_argument('--threads',type=int,default=4)
    args=p.parse_args(argv)
    if args.threads<1 or args.shards<1:raise ValueError('Positive threads/shards required.')
    if args.output_dir.resolve()==args.source_dir.resolve() or args.output_dir.resolve().is_relative_to(args.source_dir.resolve()):
        raise ValueError('Choose a new output directory outside the preserved V3 tree.')
    cv2.setNumThreads(args.threads)
    {'preflight':preflight,'pilot':pilot,'match':cache,'analyze':analyze}[args.stage](args)


if __name__=='__main__':main()
