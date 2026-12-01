"""Audit collected V3 reports and derive comparisons, without training/test access."""
import os
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('MKL_NUM_THREADS','2')
from pathlib import Path
import argparse
import hashlib
import json
import re
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from forgery.v3_artifacts import sources,read_json
from forgery.cli import file_hash,write_json

BASE=ROOT/'results/matching_v3';REPORTS=BASE/'reports';OUT=BASE/'review'
OLD=ROOT/'results/mask_study_v1/study/analysis'


def verify_sources(expected):
    actual=sources();normalized=[]
    assert set(actual)==set(expected)
    for name,value in expected.items():
        if actual[name]==value:continue
        if name=='metric/provenance.json':
            raw=(ROOT/'vendor/metric/provenance.json').read_bytes()
            if hashlib.sha256(raw.replace(b'\r\n',b'\n')).hexdigest()==value:
                normalized.append(name);continue
        raise AssertionError(f'Changed source: {name}')
    return normalized


def paired(a,b):
    b=b.set_index('image_id').loc[a.image_id].reset_index()
    assert a.group_id.tolist()==b.group_id.tolist()
    delta=a.score.to_numpy()-b.score.to_numpy()
    groups=pd.Categorical(a.group_id).codes;n=int(groups.max())+1
    totals=np.bincount(groups,weights=delta);counts=np.bincount(groups)
    rng=np.random.default_rng(42);draws=rng.multinomial(n,np.full(n,1/n),size=4000)
    estimates=draws@totals/(draws@counts)
    return {'delta_S':float(delta.mean()),'descriptive_ci95':np.quantile(estimates,[.025,.975]).tolist(),
            'n_groups':n,'draws':4000,'selection_adjusted':False}


def replay_metric(data_root):
    from forgery.data import load_manifest,resolve_path
    from forgery.metrics import OfficialEvaluator
    frame=load_manifest(ROOT/'splits/val.csv');per=pd.read_csv(REPORTS/'val_main_per_image.csv')
    subset=frame[frame.image_id.isin(per.loc[per.predicted_label==1,'image_id'])].copy()
    for row in subset.itertuples(index=False):assert file_hash(resolve_path(data_root,row.mask_path))==row.mask_sha256
    pred=pd.read_csv(REPORTS/'val_main_predictions.csv',keep_default_na=False).set_index('image_id').annotation
    measured=OfficialEvaluator(subset,data_root).score(pred.loc[subset.image_id].to_dict())
    scores=pd.DataFrame(measured['per_image']).set_index('image_id').score
    expected=per.set_index('image_id').loc[scores.index,'score']
    error=float(np.max(np.abs(scores.to_numpy()-expected.to_numpy())))
    assert error<1e-10
    write_json(OUT/'metric_replay.json',{'n_images':len(subset),
        'scope':'All nonempty V3 validation predictions replayed with original GT and unmodified official evaluator',
        'original_gt_mask_sha256_verified':True,'max_abs_per_image_score_error':error,
        'mean_oF1':float(scores.mean()),'test_evaluated':False,'new_predictions_generated':False})


def main(data_root=None):
    OUT.mkdir(exist_ok=True)
    collection=read_json(BASE/'collection.json');assert collection['complete']
    normalized_logs=[]
    for item in collection['files']:
        path=BASE/item['path']
        if file_hash(path)==item['sha256']:continue
        # Git's Windows checkout may expand LF in .out files, unlike CSV/JSON
        # whose attributes explicitly fix LF. Never relax model/report hashes.
        if item['path'].startswith('job_logs/') and hashlib.sha256(path.read_bytes().replace(b'\r\n',b'\n')).hexdigest()==item['sha256']:
            normalized_logs.append(item['path'])
        else:raise AssertionError(item['path'])
    seal=read_json(REPORTS/'complete.json');assert seal['complete'] and not seal['holdout_evaluated']
    normalized_source_metadata=verify_sources(seal['sources'])
    for name in ('summary','selected'):assert file_hash(REPORTS/(name+'.json'))==seal[name+'_sha256']
    selected=read_json(REPORTS/'selected.json')
    assert selected['validation_manifest_sha256']==file_hash(ROOT/'splits/val.csv')
    assert selected['models']['train_manifest']==file_hash(ROOT/'splits/train.csv')
    if data_root is not None:replay_metric(data_root)
    table=pd.read_csv(REPORTS/'summary.csv');data={};audit=[]
    for row in table.itertuples(index=False):
        per=pd.read_csv(REPORTS/f'{row.dataset}_{row.variant}_per_image.csv')
        pred=pd.read_csv(REPORTS/f'{row.dataset}_{row.variant}_predictions.csv',keep_default_na=False)
        assert set(per.image_id)==set(pred.image_id) and per.image_id.is_unique
        pred=pred.set_index('image_id').loc[per.image_id]
        assert np.array_equal(per.predicted_label.to_numpy(),(pred.annotation!='authentic').astype(int).to_numpy())
        assert len(per)==row.n_images and np.isclose(per.score.mean(),row.S)
        if row.dataset=='val':
            canonical=pd.read_csv(ROOT/'splits/val.csv',dtype={'image_id':str,'group_id':str}).set_index('image_id').loc[per.image_id]
            assert per.label.tolist()==canonical.label.tolist() and per.group_id.tolist()==canonical.group_id.tolist()
        assert np.isclose((per.label==per.predicted_label).mean(),row.accuracy)
        assert per.score.between(0,1).all()
        tp=int(((per.label==1)&(per.predicted_label==1)).sum());fp=int(((per.label==0)&(per.predicted_label==1)).sum())
        fn=int(((per.label==1)&(per.predicted_label==0)).sum());tn=int(((per.label==0)&(per.predicted_label==0)).sum())
        if tp+fn:assert np.isclose(tp/(tp+fn),row.recall)
        data[row.dataset,row.variant]=per
        audit.append({'dataset':row.dataset,'variant':row.variant,'TP':tp,'FP':fp,'FN':fn,'TN':tn,'S':row.S})
    pd.DataFrame(audit).to_csv(OUT/'confusion_matrices.csv',index=False)
    diag=pd.read_csv(REPORTS/'matching_diagnostics.csv');diagnostics={}
    for name,d in diag.groupby('dataset'):
        p=data[name,'main'];d=d.merge(p[['image_id','label','predicted_label']],on='image_id',validate='one_to_one')
        diagnostics[name]={'images':len(d),'zero_features':int((d.n_features==0).sum()),
            'feature_cap':int(d.feature_cap.sum()),'match_cap':int(d.match_cap_reached.sum()),
            'record_cap':int(d.record_cap_reached.sum()),'empty_panels':int(d.empty_panels.sum()),
            'nonzero_clusters':int((d.n_clusters>0).sum()),
            'nonzero_matches':int((d.n_matches>0).sum()),'median_features':float(d.n_features.median()),
            'median_matches_before_cap':float(d.n_matches_before_cap.median()),
            'median_matches_retained':float(d.n_matches.median()),
            'median_allowed_fraction':float(d.allowed_fraction.median()),
            'mean_allowed_fraction':float(d.allowed_fraction.mean()),
            'min_allowed_fraction':float(d.allowed_fraction.min()),
            'mean_retained_match_fraction':float((d.n_matches/d.n_matches_before_cap.replace(0,np.nan)).mean()),
            'total_matching_seconds':float(d.seconds_matching.sum())}
        for label in (0,1):
            subset=d[d.label==label]
            if len(subset):diagnostics[name][f'label_{label}']={
                'images':len(subset),'nonzero_clusters':int((subset.n_clusters>0).sum()),
                'match_cap':int(subset.match_cap_reached.sum()),'zero_matches':int((subset.n_matches==0).sum())}
    comparison=[];overlap=[];paired_comparisons=[];ensembles=[]
    old_methods=[('cnn','panel_neural_text','CNN anterior/painéis'),
                 ('cnn_panel_aug','panel_neural_text','CNN nova/painéis'),
                 ('vit','panel_neural_text','ViT/painéis'),
                 ('vit','full_hybrid_advisory','ViT + geometria sem veto')]
    current=data['val','main']
    for dataset in ('val','supplemental','negative_control'):
        for model,variant,label in old_methods:
            path=OLD/dataset/model
            previous=pd.read_csv(path/'per_image.csv');previous=previous[previous.variant==variant].copy()
            old_seal=read_json(path/'complete.json')
            assert file_hash(path/'per_image.csv')==old_seal['per_image_sha256']
            if dataset=='val':assert old_seal['signature']['signature']['manifest_sha256']==selected['validation_manifest_sha256']
            now=data[dataset,'main'];previous=previous.set_index('image_id').loc[now.image_id].reset_index()
            assert previous.label.tolist()==now.label.tolist()
            assert previous.group_id.tolist()==now.group_id.tolist()
            for kind,df in [('old',previous),('v3',now)]:
                forged=df[df.label==1];det=forged[forged.predicted_label==1];auth=df[df.label==0]
                comparison.append({'dataset':dataset,'method':label if kind=='old' else 'V3 principal',
                    'S':float(df.score.mean()),'recall':float((forged.predicted_label==1).mean()) if len(forged) else None,
                    'FPR':float((auth.predicted_label==1).mean()) if len(auth) else None,
                    'oF1_all_forged':float(forged.score.mean()) if len(forged) else None,
                    'oF1_detected_forged':float(det.score.mean()) if len(det) else None})
            if dataset=='val':
                paired_comparisons.append({'reference':label,**paired(now,previous)})
                pos=now.label==1;a=now.predicted_label==1;b=previous.predicted_label==1
                overlap.append({'reference':label,'detected_both':int((pos&a&b).sum()),
                    'detected_only_v3':int((pos&a&~b).sum()),'detected_only_previous':int((pos&~a&b).sum()),
                    'score_better_v3':int((pos&(now.score>previous.score+1e-9)).sum()),
                    'score_better_previous':int((pos&(previous.score>now.score+1e-9)).sum())})
            if model=='vit' and variant=='full_hybrid_advisory':
                for rule,override in [('prefer_v3_when_nonempty',now.predicted_label==1),
                                      ('v3_only_if_previous_empty',(now.predicted_label==1)&(previous.predicted_label==0))]:
                    candidate=previous.copy();candidate.loc[override,'score']=now.loc[override,'score'].to_numpy()
                    candidate.loc[override,'predicted_label']=now.loc[override,'predicted_label'].to_numpy()
                    delta=paired(candidate,previous)
                    ensembles.append({'dataset':dataset,'rule':rule,'S':float(candidate.score.mean()),
                        'baseline_S':float(previous.score.mean()),'n_overrides':int(override.sum()),**delta,
                        'exploratory_only':True,'model_selection_performed':False})
                if dataset=='val':
                    joined=now.merge(previous[['image_id','score','predicted_label']],on='image_id',suffixes=('_v3','_previous'))
                    joined.to_csv(OUT/'paired_per_image.csv',index=False)
    pd.DataFrame(comparison).drop_duplicates().to_csv(OUT/'comparison.csv',index=False)
    pd.DataFrame(overlap).to_csv(OUT/'detection_overlap.csv',index=False)
    pd.DataFrame(ensembles).to_csv(OUT/'exploratory_combinations.csv',index=False)
    training={}
    for task in ('panel','text'):
        info=read_json(BASE/f'detectors/{task}/training.json');history=pd.read_csv(BASE/f'detectors/{task}/run/results.csv')
        assert info['complete'] and info['source_train_sha256']==file_hash(ROOT/'splits/train.csv')
        assert info['checkpoint_sha256']==selected['models'][task]
        verify_sources(info['signature']['sources'])
        log=next((BASE/'job_logs').glob(f't3-v3-{task}-*.out')).read_text(encoding='utf-8')
        found=re.search(r'best results observed at epoch\s+(\d+)',log,re.IGNORECASE)
        best=history.loc[history['metrics/mAP50-95(B)'].idxmax()]
        training[task]={'seconds':info['seconds'],'epochs':len(history),
            'best_epoch_reported':int(found[1]) if found else None,
            'best_mAP50_95_epoch':int(best.epoch),'best_mAP50':float(best['metrics/mAP50(B)']),
            'best_mAP50_95':float(best['metrics/mAP50-95(B)']),
            'best_precision':float(best['metrics/precision(B)']),'best_recall':float(best['metrics/recall(B)']),
            'validation':'inner synthetic/weak labels only; no real layout accuracy claim'}
    source=pd.read_csv(BASE/'detector_data/source_train.csv',dtype={'image_id':str,'group_id':str})
    usage=pd.read_csv(BASE/'detector_data/source_usage.csv',dtype={'image_id':str})
    assert source.label.eq(0).all() and source.split.eq('train').all()
    groups=dict(zip(source.image_id,source.group_id));a={groups[x] for x in usage[usage.partition=='train'].image_id};b={groups[x] for x in usage[usage.partition=='val'].image_id}
    assert not a&b
    positives=current[(current.label==1)&(current.predicted_label==1)]
    summary={'audit':{'collection_files_verified':len(collection['files']),'sources_match':True,
        'source_metadata_verified_after_CRLF_normalization':normalized_source_metadata,
        'logs_verified_after_CRLF_normalization':normalized_logs,
        'summaries_recomputed':len(audit),'val_manifest_sha256':selected['validation_manifest_sha256'],
        'authentic_train_sources':len(source),'synthetic_train_val_group_overlap':len(a&b),'holdout_evaluated':False},
        'training':training,'diagnostics':diagnostics,'paired_comparisons':paired_comparisons,
        'detected_forged':{'n_images':len(positives),'mean_oF1':float(positives.score.mean()),
            'median_oF1':float(positives.score.median()),'min_oF1':float(positives.score.min()),
            'mean_union_dice':float(positives.union_dice.mean()),'total_pred_instances':int(positives.n_pred.sum()),
            'total_gt_instances':int(positives.n_gt.sum())},
        'metric_decomposition':{'val_authentic_contribution':float(((current.label==0)&(current.predicted_label==0)).mean()),
                                'val_forged_contribution':float(positives.score.sum()/len(current))},
        'caveat':'Exploratory comparisons and descriptive intervals on reused validation. Supplemental diagnostics are not used for selection.'}
    if (OUT/'metric_replay.json').is_file():summary['official_metric_replay']=read_json(OUT/'metric_replay.json')
    if (OUT/'matching_probe.json').is_file():
        probe=read_json(OUT/'matching_probe.json');summary['matching_probe_scope']=probe['scope']
        pd.DataFrame([{'image_id':r['image_id'],'mode':r['mode'],'n_matches_before_cap':r['matches_before_cap'],
            'n_matches_retained':r['matches_retained'],'global_inliers':r['first_global_fit']['n_inliers'],
            'global_inlier_ratio':r['first_global_fit']['ratio'],'records_global':r['records_global'],
            'records_local':r['records_local']} for r in probe['observations']]).to_csv(OUT/'matching_probe.csv',index=False)
    write_json(OUT/'summary.json',summary)
    fig,axes=plt.subplots(1,3,figsize=(16,5))
    comp=pd.DataFrame(comparison).drop_duplicates();labels=['CNN nova/painéis','ViT/painéis','ViT + geometria sem veto','V3 principal']
    for ax,(dataset,metric,title) in zip(axes,[('val','S','S oficial — validação'),('val','recall','Recall de falsificações — validação'),('supplemental','oF1_all_forged','oF1 — supplemental (só falsas)')]):
        rows=comp[comp.dataset==dataset].set_index('method').loc[labels]
        ax.barh(labels,rows[metric],color=['#7f8c8d','#5279a4','#29836b','#b75046']);ax.set_xlim(0,1);ax.set_title(title)
        for i,value in enumerate(rows[metric]):ax.text(value+.012,i,f'{value:.3f}',va='center',fontsize=9)
    fig.tight_layout();fig.savefig(OUT/'comparison.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,task in zip(axes,('panel','text')):
        h=pd.read_csv(BASE/f'detectors/{task}/run/results.csv')
        ax.plot(h.epoch,h['metrics/mAP50(B)'],label='mAP50');ax.plot(h.epoch,h['metrics/mAP50-95(B)'],label='mAP50–95')
        ax.set_ylim(0,1.01);ax.set_title(task+' — validação sintética');ax.set_xlabel('Época');ax.legend()
    fig.tight_layout();fig.savefig(OUT/'training.png',dpi=150);plt.close(fig)
    print(json.dumps(summary,indent=2,ensure_ascii=False))
    print(pd.DataFrame(overlap).to_string(index=False));print(pd.DataFrame(ensembles).to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',type=Path,help='Optional original raw dataset for independent replay of nonempty validation masks.')
    main(parser.parse_args().data_root)
