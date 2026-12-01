"""Derived review only: no training, threshold selection, or test data access."""
import os
os.environ['OMP_NUM_THREADS']='2'
os.environ['MKL_NUM_THREADS']='2'
import ast, hashlib, json, math
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'results/mask_study_v1'
OUT=BASE/'review'
OUT.mkdir(exist_ok=True)
study=BASE/'study'
table=pd.concat([pd.read_csv(study/name) for name in ['comparison_cnn_vit_dino.csv','comparison_cnn_panel_aug.csv']],ignore_index=True)
tables={};audit=[];checkpoints={}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
for dataset in ['val','supplemental','negative_control']:
 for model in ['cnn','vit','dino','cnn_panel_aug']:
  path=study/'analysis'/dataset/model
  frame=pd.read_csv(path/'per_image.csv')
  seal=json.loads((path/'complete.json').read_text())
  checkpoints.setdefault(model,set()).add(seal['signature']['signature']['checkpoint_sha256'])
  hash_ok=sha(path/'per_image.csv')==seal['per_image_sha256'] and sha(path/'summary.csv')==seal['summary_sha256']
  assert hash_ok,(dataset,model,'hash')
  assert not frame.duplicated(['variant','image_id']).any()
  tables[dataset,model]=frame
  for variant,data in frame.groupby('variant'):
   row=table[(table.dataset==dataset)&(table.model==model)&(table.variant==variant)].iloc[0]
   assert len(data)==row.n_images and np.isclose(data.score.mean(),row.S)
   for y,yp,key in [(1,1,'TP'),(0,1,'FP'),(1,0,'FN'),(0,0,'TN')]:
    assert ((data.label==y)&(data.predicted_label==yp)).sum()==row[key]
   positive=data[data.label==1]
   if len(positive):
    assert np.isclose(positive.union_dice.mean(),row.union_dice_all_forged)
    assert np.isclose(positive.score.mean(),row.oF1_all_forged)
   assert data.score.between(0,1).all()
  audit.append({'dataset':dataset,'model':model,'hashes_match':hash_ok,'rows':len(frame),'variants':frame.variant.nunique()})
assert all(len(x)==1 for x in checkpoints.values())
table.to_csv(OUT/'all_variants.csv',index=False)

def scores(model,variant,dataset='val'):
 data=tables[dataset,model]
 return data[data.variant==variant].set_index('image_id')[['group_id','score']]
def bootstrap(a,b):
 assert set(a.index)==set(b.index)
 b=b.reindex(a.index)
 assert a.group_id.tolist()==b.group_id.tolist()
 difference=(a.score-b.score).to_numpy()
 g=pd.Categorical(a.group_id).codes;n=int(g.max())+1
 totals=np.bincount(g,weights=difference);counts=np.bincount(g)
 draws=np.random.default_rng(42).multinomial(n,np.full(n,1/n),size=4000)
 values=draws@totals/(draws@counts)
 return {'delta_S':float(difference.mean()),'ci95_descriptive':np.quantile(values,[.025,.975]).tolist(),'groups':n,
         'draws':4000,'selection_adjusted':False}
comparisons=[]
for variant in ['panel_neural_text','full_neural_text','panel_hybrid_advisory']:
 comparisons.append({'comparison':f'CNN new minus old: {variant}',**bootstrap(scores('cnn_panel_aug',variant),scores('cnn',variant))})
reference=pd.read_csv(ROOT/'outputs/pipeline_v1/calibration/hybrid_no_graph/per_image_scores.csv',dtype={'image_id':str}).set_index('image_id')
ref_groups=pd.read_csv(ROOT/'splits/val.csv',dtype={'image_id':str,'group_id':str}).set_index('image_id').group_id
reference['group_id']=ref_groups
comparisons.append({'comparison':'ViT full advisory minus V1 hybrid',**bootstrap(scores('vit','full_hybrid_advisory'),reference)})
pd.DataFrame(comparisons).to_csv(OUT/'paired_comparisons.csv',index=False)

text=[];localization=[]
for (dataset,model),df in tables.items():
 if dataset=='negative_control':continue
 d=df[df.variant=='panel_neural_text'];g=d[d.label==1]
 f=g.gt_pixels_excluded_as_text_fraction
 text.append({'dataset':dataset,'model':model,'mean_GT_excluded':float(f.mean()),'median_GT_excluded':float(f.median()),
              'max_GT_excluded':float(f.max()),'n_GT_excluded_over_10pct':int((f>.1).sum())})
 detected=g[g.predicted_label==1]
 localization.append({'dataset':dataset,'model':model,'detected':len(detected),'zero_overlap':int(detected.zero_overlap.sum()),
     'total_n_pred':int(d.n_pred.sum()),'n_excess_forged':int((g.n_pred>g.n_gt).sum()),
     'mean_union_dice_forged':float(g.union_dice.mean()),'median_pixel_recall_detected':float(detected.pixel_recall.median()),
     'mean_neural_vetoes_panel_hard':float(df[df.variant=='panel_hybrid_hard'].neural_vetoes.mean())})

query=pd.read_csv(study/'panel_retrieval/per_query.csv')
retrieval={}
for method,df in query.groupby('method'):
 df=df.copy();random_rows=[]
 for r in df.itertuples(index=False):
  n=len(ast.literal_eval(r.ranked_panels));p=r.n_targets;k=min(4,n)
  random_rows.append({'recall_at_1':1/n,'recall_at_4':k/n,'hit_at_1':p/n,
    'hit_at_4':1-(math.comb(n-p,k)/math.comb(n,k) if n-p>=k else 0)})
 retrieval[method]={'measured':{k:float(df[k].mean()) for k in ['recall_at_1','recall_at_4','hit_at_1','hit_at_4']},
                    'random_expected_same_candidates':pd.DataFrame(random_rows).mean().to_dict()}
gen=query[query.method=='generic_imagenet'].set_index(['image_id','source_panel']).sort_index()
ssl=query[query.method=='lejepa_adapted'].set_index(['image_id','source_panel']).sort_index()
assert gen.index.equals(ssl.index)
for metric in ['recall_at_1','recall_at_4','hit_at_1','hit_at_4']:
 a=pd.DataFrame({'group_id':ssl.group_id.to_numpy(),'score':ssl[metric].astype(float).to_numpy()})
 b=pd.DataFrame({'group_id':gen.group_id.to_numpy(),'score':gen[metric].astype(float).to_numpy()})
 stats=bootstrap(a,b)
 stats['delta']=stats.pop('delta_S')
 retrieval['paired_'+metric]=stats
coverage=pd.read_csv(study/'panel_retrieval/pair_coverage.csv')
retrieval['coverage']={'sampled':len(coverage),'no_separate_panels':int((coverage.n_panels==0).sum()),
                        'eligible':int((coverage.n_positive_pairs>0).sum()),'queries_per_method':len(gen)}

representative=[]
for label,model,variant in [('CNN antiga por painel','cnn','panel_neural_text'),
                            ('CNN nova por painel','cnn_panel_aug','panel_neural_text'),
                            ('ViT por painel','vit','panel_neural_text'),
                            ('DINO híbrido com veto','dino','panel_hybrid_hard'),
                            ('ViT figura inteira sem veto','vit','full_hybrid_advisory')]:
 row={'method':label}
 for dataset in ['val','supplemental','negative_control']:
  item=table[(table.dataset==dataset)&(table.model==model)&(table.variant==variant)].iloc[0]
  for key in ['S','recall','FPR','oF1_all_forged','detected_zero_overlap','FP']:
   row[f'{dataset}_{key}']=item[key]
 representative.append(row)
pd.DataFrame(representative).to_csv(OUT/'representative_comparison.csv',index=False)
summary={'audit':audit,'checkpoint_hashes':{k:list(v)[0] for k,v in checkpoints.items()},
         'paired_comparisons':comparisons,'text_exclusion':text,'neural_localization':localization,
         'panel_retrieval':retrieval,'local_test_opened':False,'training_performed':False,
         'source_sha256':sha(Path(__file__)),
         'input_comparison_sha256':{name:sha(study/name) for name in ['comparison_cnn_vit_dino.csv','comparison_cnn_panel_aug.csv']},
         'note':'Exploratory results; intervals are descriptive, clustered by group and not adjusted for model selection.'}
(OUT/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')

plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,axs=plt.subplots(1,2,figsize=(12.5,4.5),layout='constrained')
names=['cnn','cnn_panel_aug','vit','dino'];labels=['CNN antiga','CNN nova','ViT','DINO'];x=np.arange(4);w=.25
for offset,variant,title,color in [(-w,'panel_neural_text','Neural','#537da5'),(0,'panel_hybrid_hard','Híbrido com veto','#bd625e'),(w,'panel_hybrid_advisory','Híbrido sem veto','#66a08a')]:
 for ax,dataset in zip(axs,['val','supplemental']):
  vals=[float(table[(table.dataset==dataset)&(table.model==n)&(table.variant==variant)].iloc[0].S) for n in names]
  bars=ax.bar(x+offset,vals,width=w,label=title,color=color)
  ax.bar_label(bars,fmt='%.3f',padding=3,fontsize=8)
for ax,title,ylim in zip(axs,['Validação: 766 imagens','Suplementares: 44 imagens falsas'],[.70,.29]):
 ax.set_xticks(x,labels);ax.set_title(title);ax.set_ylim(0,ylim);ax.set_ylabel('S oficial')
axs[0].axhline(.6087211388921392,color='#333',linestyle='--',linewidth=1,label='V1 na validação')
fig.legend(*axs[0].get_legend_handles_labels(),loc='outside lower center',ncol=4,fontsize=9)
fig.savefig(OUT/'mask_ablation_comparison.png',dpi=170);plt.close(fig)
h=pd.DataFrame(json.loads((BASE/'training/history.json').read_text()))
fig,axs=plt.subplots(1,2,figsize=(11,3.6),layout='constrained')
axs[0].plot(h.epoch,h.train_loss,label='Treino aumentado');axs[0].plot(h.epoch,h.validation_loss,label='Validação global');axs[0].legend()
axs[0].set_title('CNN nova: perdas em entradas diferentes');axs[0].set_xlabel('Época');axs[0].set_ylabel('BCE + Dice')
axs[1].plot(h.epoch,h.S,color='#537da5');axs[1].set_title('S na seleção: limiar 0,5, componentes');axs[1].set_xlabel('Época');axs[1].set_ylabel('S oficial')
fig.savefig(OUT/'cnn_training.png',dpi=170);plt.close(fig)
print(json.dumps({'paired_comparisons':comparisons,'text_exclusion':text[:4],
                  'localization':localization,'retrieval':retrieval},indent=2,ensure_ascii=False))
