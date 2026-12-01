"""Label-free V3 inference from own trained detectors and validation selection.

Runs in the repository/environment used to train V3. An offline portable Kaggle
package should be frozen only after examining V3 validation/runtime reports.
"""
import argparse
from pathlib import Path
import sys
import time
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from forgery.cli import file_hash,write_json
from forgery.v3_artifacts import read_json,sources,environment
from forgery.data import IMAGE_SUFFIXES,load_rgb
from forgery.detectors_v3 import LayoutPredictor
from forgery.matching_v3 import detect,VARIANTS
from forgery.metrics import encode_masks


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment',type=Path,default=Path('outputs/matching_v3'))
    p.add_argument('--images',type=Path,required=True);p.add_argument('--sample-submission',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='0');p.add_argument('--threads',type=int,default=4)
    a=p.parse_args(argv)
    selected=read_json(a.experiment/'reports/selected.json')
    if selected['sources']!=sources() or selected['variant'] not in VARIANTS:raise ValueError('Selection source revision changed.')
    if a.threads<1:raise ValueError('Positive CPU thread limit required.')
    import cv2,torch
    cv2.setNumThreads(a.threads);torch.set_num_threads(a.threads)
    if a.output.exists():raise FileExistsError('Preserve existing submission.')
    sample=pd.read_csv(a.sample_submission,dtype=str,keep_default_na=False)
    if list(sample.columns)!=['case_id','annotation'] or sample.empty or sample.case_id.duplicated().any():raise ValueError('Invalid sample submission schema/IDs.')
    paths=[p for p in a.images.rglob('*') if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES];lookup={p.stem:p for p in paths}
    if len(paths)!=len(lookup) or set(lookup)!=set(sample.case_id):raise ValueError('Images must exactly match sample IDs, including hidden runtime IDs.')
    predictor=LayoutPredictor(a.experiment/'detectors/panel',a.experiment/'detectors/text',selected['config'],a.device)
    if predictor.provenance!=selected['models']:raise ValueError('Model selection hashes differ.')
    started=time.perf_counter();rows=[];diagnostics=[]
    for i,case_id in enumerate(sample.case_id):
        image=load_rgb(lookup[case_id]);layout=predictor(image)
        masks,diag=detect(image,layout,selected['config'],selected['variant'])
        rows.append({'case_id':case_id,'annotation':encode_masks(masks,image.shape[:2])})
        diagnostics.append({'case_id':case_id,'n_instances':len(masks),'matching':diag})
        print(f'Inference {i+1}/{len(sample)}',flush=True)
    a.output.parent.mkdir(parents=True,exist_ok=True);pd.DataFrame(rows).to_csv(a.output,index=False)
    write_json(a.output.with_suffix('.provenance.json'),{'n_images':len(rows),'selected':selected,
        'seconds':time.perf_counter()-started,'label_free_inference':True,'evaluation_performed':False,
        'submission_sha256':file_hash(a.output),'environment':environment(),'diagnostics':diagnostics})


if __name__=='__main__':main()
