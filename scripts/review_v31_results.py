"""Derived V3.1 audit/comparison; optional independent GT metric replay, no test."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='2'
import argparse
import hashlib
import importlib.util
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from forgery.cli import file_hash,write_json
from forgery.v3_artifacts import read_json
from forgery.pipeline_v31 import implementation
from forgery.data import load_manifest,verify_manifest_files,load_rgb,load_instance_masks,resolve_path
from forgery.metrics import OfficialEvaluator,validate_annotation

spec=importlib.util.spec_from_file_location('review_v3_helpers',ROOT/'scripts/review_v3_results.py')
helpers=importlib.util.module_from_spec(spec);spec.loader.exec_module(helpers)
BASE=ROOT/'results/matching_v31';REPORTS=BASE/'reports';OUT=BASE/'review'


def example_figure(data_root, supplemental_manifest):
    """Illustrative post-hoc case; it is not used for selection or estimation."""
    image_id='diagnostic:supplemental:13977'
    row=load_manifest(supplemental_manifest).set_index('image_id').loc[image_id]
    rgb=load_rgb(resolve_path(data_root,row.image_path));shape=rgb.shape[:2]
    truth=load_instance_masks(resolve_path(data_root,row.mask_path),*shape)
    panels=[('Anotação de referência',truth)]
    for name,folder,variant in [('V3',ROOT/'results/matching_v3/reports','main'),('V3.1',REPORTS,'selective')]:
        annotation=pd.read_csv(folder/f'supplemental_{variant}_predictions.csv',keep_default_na=False).set_index('image_id').loc[image_id,'annotation']
        score=pd.read_csv(folder/f'supplemental_{variant}_per_image.csv').set_index('image_id').loc[image_id,'score']
        panels.append((f'{name}: S = {score:.4f}',validate_annotation(annotation,shape)))
    fig,axes=plt.subplots(1,3,figsize=(15,6))
    colors=np.array([[0.1,1.0,0.7],[1.0,0.65,0.0],[0.4,0.7,1.0]])
    for ax,(title,masks) in zip(axes,panels):
        ax.imshow(rgb)
        for i,mask in enumerate(masks):
            overlay=np.zeros((*shape,4));overlay[mask,:3]=colors[i%len(colors)];overlay[mask,3]=.45
            ax.imshow(overlay);ax.contour(mask,levels=[.5],colors=[colors[i%len(colors)]],linewidths=.8)
        ax.set_title(title+f' | {len(masks)} instâncias');ax.axis('off')
    fig.suptitle('Supplemental 13977 — máscaras em cores; exemplo ilustrativo, sem ajuste de parâmetros')
    fig.tight_layout();fig.savefig(OUT/'supplemental_13977_comparison.png',dpi=150);plt.close(fig)


def main(data_root=None,supplemental_manifest=None):
    OUT.mkdir(exist_ok=True);collection=read_json(BASE/'collection.json');assert collection['complete'];normalized=[]
    for item in collection['files']:
        path=BASE/item['path']
        if file_hash(path)==item['sha256']:continue
        if item['path'].startswith('job_logs/') and hashlib.sha256(path.read_bytes().replace(b'\r\n',b'\n')).hexdigest()==item['sha256']:
            normalized.append(item['path']);continue
        raise AssertionError(f'Changed collected artifact: {path}')
    seal=read_json(REPORTS/'complete.json');assert seal['complete'] and not seal['holdout_evaluated']
    actual=implementation()
    for key,expected in seal['sources'].items():
        if actual[key]==expected:continue
        assert key=='v3/metric/provenance.json'
        assert hashlib.sha256((ROOT/'vendor/metric/provenance.json').read_bytes().replace(b'\r\n',b'\n')).hexdigest()==expected
    for name in ('selected','summary'):assert file_hash(REPORTS/(name+'.json'))==seal[name+'_sha256']
    selected=read_json(REPORTS/'selected.json');variant=selected['variant'];assert variant=='selective'
    val=load_manifest(ROOT/'splits/val.csv');assert selected['validation_manifest_sha256']==file_hash(ROOT/'splits/val.csv')
    old_selection=read_json(ROOT/'results/matching_v3/reports/selected.json')
    assert selected['source_models']==old_selection['models']
    assert selected['source_selection_sha256']==file_hash(ROOT/'results/matching_v3/reports/selected.json')
    summary=pd.read_csv(REPORTS/'summary.csv');frames={};confusion=[];strata=[]
    for row in summary.itertuples(index=False):
        p=pd.read_csv(REPORTS/f'{row.dataset}_{row.variant}_per_image.csv')
        pred=pd.read_csv(REPORTS/f'{row.dataset}_{row.variant}_predictions.csv',keep_default_na=False).set_index('image_id')
        assert set(p.image_id)==set(pred.index) and p.image_id.is_unique and pred.index.is_unique
        assert p.predicted_label.tolist()==(pred.loc[p.image_id,'annotation']!='authentic').astype(int).tolist()
        assert len(p)==row.n_images and np.isclose(p.score.mean(),row.S) and p.score.between(0,1).all()
        if row.dataset=='val':
            canonical=val.set_index('image_id').loc[p.image_id]
            assert p.label.tolist()==canonical.label.tolist() and p.group_id.tolist()==canonical.group_id.tolist()
        tp=int(((p.label==1)&(p.predicted_label==1)).sum());fp=int(((p.label==0)&(p.predicted_label==1)).sum())
        fn=int(((p.label==1)&(p.predicted_label==0)).sum());tn=int(((p.label==0)&(p.predicted_label==0)).sum())
        assert np.isclose((tp+tn)/len(p),row.accuracy)
        if tp+fn:assert np.isclose(tp/(tp+fn),row.recall)
        confusion.append({'dataset':row.dataset,'variant':row.variant,'TP':tp,'FP':fp,'FN':fn,'TN':tn})
        frames[row.dataset,row.variant]=p
        if row.variant==variant:
            forged=p[p.label==1].copy()
            forged['area_bin']=pd.cut(forged.gt_area_fraction,[0,.001,.01,.1,1],labels=['<=0.1%','0.1–1%','1–10%','>10%'],include_lowest=True)
            forged['instance_bin']=np.where(forged.n_gt==1,'one','multiple')
            for axis in ('area_bin','instance_bin'):
                for value,d in forged.groupby(axis,observed=True):
                    strata.append({'dataset':row.dataset,'axis':axis,'stratum':str(value),'n':len(d),
                        'recall':float(d.predicted_label.mean()),'oF1_all_forged':float(d.score.mean()),
                        'union_dice':float(d.union_dice.mean()),'n_pred':int(d.n_pred.sum()),'n_gt':int(d.n_gt.sum())})
    pd.DataFrame(confusion).to_csv(OUT/'confusion_matrices.csv',index=False);pd.DataFrame(strata).to_csv(OUT/'failure_strata.csv',index=False)
    comparisons=[];methods={};current=frames['val',variant]
    for label,path,filter_variant in [
        ('V3',ROOT/'results/matching_v3/reports/val_main_per_image.csv',None),
        ('ViT + geometry',ROOT/'results/mask_study_v1/study/analysis/val/vit/per_image.csv','full_hybrid_advisory'),
        ('V1 hybrid',ROOT/'outputs/pipeline_v1/calibration/hybrid_no_graph/per_image_scores.csv',None)]:
        if not path.is_file():continue
        p=pd.read_csv(path)
        if filter_variant:p=p[p.variant==filter_variant].copy()
        if 'group_id' not in p:p=p.merge(val[['image_id','group_id']],on='image_id',validate='one_to_one')
        p=p.set_index('image_id').loc[current.image_id].reset_index()
        assert p.label.tolist()==current.label.tolist() and p.group_id.tolist()==current.group_id.tolist()
        methods[label]=p
        comparisons.append({'comparison':'selective minus '+label,**helpers.paired(current,p)})
    for other in ('k5_only','local_support','selective_no_merge'):
        comparisons.append({'comparison':'selective minus '+other,**helpers.paired(current,frames['val',other])})
    pd.DataFrame(comparisons).to_csv(OUT/'paired_comparisons.csv',index=False)
    combined=current[['image_id','group_id','label','score','predicted_label','n_gt','n_pred','gt_area_fraction']].copy()
    for label,p in methods.items():
        combined['score_'+label]=p.score.to_numpy();combined['prediction_'+label]=p.predicted_label.to_numpy()
    combined.to_csv(OUT/'paired_per_image.csv',index=False)
    funnel=pd.read_csv(REPORTS/'matching_funnel.csv');fits=pd.read_csv(REPORTS/'ransac_fits.csv');matching=[];runtime={}
    original_diag=pd.read_csv(ROOT/'results/matching_v3/reports/matching_diagnostics.csv')
    for dataset,group in funnel.groupby('dataset'):
        unique=group.drop_duplicates('image_id');old=original_diag[original_diag.dataset==dataset]
        runtime[dataset]={'matching_all_three_policies_seconds':float(unique.seconds_all_policies.sum()),
            'median_seconds':float(unique.seconds_all_policies.median()),'p95_seconds':float(unique.seconds_all_policies.quantile(.95)),
            'v3_all_three_branches_seconds':float(old.seconds_matching.sum()),
            'speedup_vs_v3':float(old.seconds_matching.sum()/unique.seconds_all_policies.sum()),
            'scope':'Cached layouts, RGB loading + SIFT + three matching policies. Mask generation/scoring/YOLO and queues excluded; not Kaggle latency.'}
        for policy,d in group.groupby('policy'):
            f=fits[(fits.dataset==dataset)&(fits.policy==policy)]
            matching.append({'dataset':dataset,'policy':policy,'images':len(d),'feature_cap':int(d.feature_cap.sum()),
                'match_cap':int(d.match_cap_reached.sum()),'record_cap':int(d.record_cap_reached.sum()),
                'median_candidates_before_cap':float(d.n_matches_before_cap.median()),'median_candidates':float(d.n_matches.median()),
                'images_with_records':int((d.n_clusters>0).sum()),'images_with_global_records':int((d.global_records>0).sum()),
                'images_with_local_records':int((d.local_records>0).sum()),
                'global_fit_status':f[f.phase=='global'].status.value_counts().to_dict()})
    pd.DataFrame([{k:v for k,v in d.items() if not isinstance(v,dict)} for d in matching]).to_csv(OUT/'matching_summary.csv',index=False)
    replay={}
    if data_root is not None:
        for dataset,manifest in [('val',ROOT/'splits/val.csv'),('supplemental',supplemental_manifest)]:
            if manifest is None:continue
            frame=load_manifest(manifest)
            assert set(frame.split)==({'val'} if dataset=='val' else {'diagnostic'})
            assert set(frame.image_id)==set(frames[dataset,variant].image_id)
            verify_manifest_files(frame,data_root)
            predictions=pd.read_csv(REPORTS/f'{dataset}_{variant}_predictions.csv',keep_default_na=False).set_index('image_id').annotation.to_dict()
            score=OfficialEvaluator(frame,data_root).score(predictions,detailed=False)
            expected=float(summary[(summary.dataset==dataset)&(summary.variant==variant)].S.iloc[0])
            assert abs(score['S']-expected)<1e-10
            replay[dataset]={'n_images':len(frame),'S_independent_replay':score['S'],'reported_S':expected,
                'absolute_error':abs(score['S']-expected),'image_and_GT_mask_hashes_verified':True,'manifest_sha256':file_hash(manifest)}
            write_json(OUT/'metric_replay.json',replay)
            print('Independent official replay:',dataset,score,flush=True)
    old_supp=pd.read_csv(ROOT/'results/mask_study_v1/study/analysis/supplemental/vit/per_image.csv')
    old_supp=old_supp[old_supp.variant=='full_hybrid_advisory']
    sup=frames['supplemental',variant]
    comparisons.append({'comparison':'supplemental selective minus prior advisory',**helpers.paired(sup,old_supp)})
    pd.DataFrame(comparisons).to_csv(OUT/'paired_comparisons.csv',index=False)
    result={'audit':{'collected_files_verified':len(collection['files']),'logs_verified_after_CRLF_normalization':normalized,
        'source_code_hashes_match':True,'summaries_recomputed':len(summary),'same_validation_manifest':True,
        'same_detector_checkpoints':True,'selection':variant,'holdout_evaluated':False,'retraining_performed':False},
        'runtime':runtime,'matching':matching,'comparisons':comparisons,'official_metric_replay':replay,
        'interpretation_limits':['Repeated validation selection; bootstrap intervals are descriptive, not selection-adjusted.',
            'Supplemental contains 44 forged images only; cannot measure authentic false positives there.',
            'Eight negative controls are insufficient to certify a real-world FPR.',
            'Local scores and supplemental scores are not Kaggle leaderboard scores.']}
    write_json(OUT/'summary.json',result)
    fig,axes=plt.subplots(1,3,figsize=(15,4.5))
    plots={**methods,'V3.1 selective':current}
    labels=[label for label in ['V1 hybrid','ViT + geometry','V3','V3.1 selective'] if label in plots]
    colors={'V1 hybrid':'#758b9e','ViT + geometry':'#568078','V3':'#b45549','V3.1 selective':'#257745'}
    for ax,metric,title in [(axes[0],'S','S oficial — validação'),(axes[1],'recall','Recall de falsas — validação'),(axes[2],'FPR','Falsos positivos — validação')]:
        vals=[]
        for label in labels:
            p=plots[label]
            vals.append(float(p.score.mean()) if metric=='S' else float(p[p.label==(1 if metric=='recall' else 0)].predicted_label.mean()))
        ax.barh(labels,vals,color=[colors[label] for label in labels]);ax.set_xlim(0,1);ax.set_title(title)
        for i,value in enumerate(vals):ax.text(value+.01,i,f'{value:.3f}',va='center',fontsize=9)
    fig.tight_layout();fig.savefig(OUT/'comparison.png',dpi=160);plt.close(fig)
    if data_root is not None and supplemental_manifest is not None:
        example_figure(data_root,supplemental_manifest)
    print(pd.DataFrame(confusion).to_string(index=False));print(pd.DataFrame(comparisons).to_string(index=False));print(pd.DataFrame(matching).to_string(index=False));print(runtime)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data-root',type=Path)
    p.add_argument('--supplemental-manifest',type=Path)
    a=p.parse_args();main(a.data_root,a.supplemental_manifest)
