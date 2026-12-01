"""Collect reports, own-detector training curves/provenance and job logs for Git."""
import argparse
from pathlib import Path
import shutil
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from forgery.cli import write_json,file_hash
from forgery.v3_artifacts import read_json


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=Path('outputs/matching_v3'))
    p.add_argument('--output',type=Path,default=Path('results/matching_v3'));a=p.parse_args(argv)
    files=[]
    candidates=[]
    for directory in ('reports','detectors/panel','detectors/text'):
        candidates.extend((path,Path(directory)/path.relative_to(a.source/directory)) for path in (a.source/directory).rglob('*')
                          if path.is_file() and path.suffix in {'.json','.csv','.yaml','.png'})
    for name in ('metadata.json','source_usage.csv','source_train.csv'):
        candidates.append((a.source/'detector_data'/name,Path('detector_data')/name))
    candidates.extend((path,Path('job_logs')/path.name) for path in Path('logs').glob('t3-v3-*.out'))
    for path,relative in candidates:
        if not path.is_file() or path.stat().st_size>20*1024*1024:continue
        target=a.output/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target)
        files.append({'path':str(relative).replace('\\','/'),'sha256':file_hash(target)})
    marker=a.source/'reports/complete.json'
    complete=read_json(marker).get('complete',False) if marker.is_file() else False
    write_json(a.output/'collection.json',{'files':files,'weights_included':False,'cache_included':False,
        'complete':complete})
    print(f'{len(files)} small reports collected in {a.output}. Check collection.complete before interpreting results.')


if __name__=='__main__':main()
