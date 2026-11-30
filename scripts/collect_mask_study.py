"""Copy small, reviewable study outputs to Git-friendly results/; never weights/data."""
import argparse
import json
from pathlib import Path
import shutil


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study',type=Path,default=Path('outputs/mask_study_v1'))
    p.add_argument('--training',type=Path,default=Path('outputs/cnn_panel_aug_v1'))
    p.add_argument('--output',type=Path,default=Path('results/mask_study_v1'))
    a=p.parse_args(argv)
    a.output.mkdir(parents=True,exist_ok=True)
    copied=[]
    for source,label in [(a.study,'study'),(a.training,'training')]:
        if not source.exists():continue
        for path in sorted(source.rglob('*')):
            relative=path.relative_to(source)
            if (not path.is_file() or 'probabilities' in relative.parts
                    or path.suffix.lower() not in {'.json','.csv','.yaml','.png'}):continue
            if path.stat().st_size>20*1024*1024:continue
            target=a.output/label/relative
            target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target)
            copied.append(str(target.relative_to(a.output)))
    for path in [*Path('outputs').glob('parity_cluster*.parity.json'),
                 *Path('outputs').glob('parity_cluster*.provenance.json')]:
        if path.is_file():
            target=a.output/path.name;shutil.copyfile(path,target);copied.append(path.name)
    for path in [*Path('logs').glob('t3-mask-*.out'), *Path('logs').glob('t3-v2-retrain-*.out')]:
        if path.stat().st_size>5*1024*1024:continue
        target=a.output/'logs'/path.name;target.parent.mkdir(exist_ok=True)
        shutil.copyfile(path,target);copied.append(str(target.relative_to(a.output)))
    (a.output/'collection.json').write_text(json.dumps({'files':copied,'weights_included':False,
        'raw_images_included':False,'probabilities_included':False},indent=2),encoding='utf-8')
    print(f'{len(copied)} reports copied to {a.output}')


if __name__=='__main__':main()
