"""Collect only small V3.1 reports/provenance; never datasets, weights or geometry."""
import argparse
from pathlib import Path
import shutil
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from forgery.cli import file_hash,write_json
from forgery.v3_artifacts import read_json


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=Path('outputs/matching_v31'))
    p.add_argument('--output',type=Path,default=Path('results/matching_v31'));a=p.parse_args(argv)
    candidates=[]
    for path in (a.source/'reports').rglob('*'):
        if path.is_file() and path.suffix in {'.json','.csv','.png'}:candidates.append((path,Path('reports')/path.relative_to(a.source/'reports')))
    for path in (a.source/'pilot').glob('*'):
        if path.is_file() and path.suffix in {'.json','.csv'}:candidates.append((path,Path('pilot')/path.name))
    candidates.extend((p,Path('job_logs')/p.name) for p in Path('logs').glob('t3-v31-*.out'))
    files=[]
    for path,relative in candidates:
        if path.stat().st_size>20*1024*1024:continue
        target=a.output/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target)
        files.append({'path':relative.as_posix(),'sha256':file_hash(target)})
    marker=a.source/'reports/complete.json';complete=read_json(marker).get('complete',False) if marker.is_file() else False
    write_json(a.output/'collection.json',{'complete':complete,'files':files,'weights_included':False,
        'raw_data_included':False,'new_neural_inference_performed':False,'retraining_performed':False})
    print(f'{len(files)} reports collected in {a.output}; complete={complete}')


if __name__=='__main__':main()
