"""V3 integrity helpers. V1/V2 sources and caches deliberately stay unchanged."""
from __future__ import annotations
import hashlib
import importlib.metadata
import json
from pathlib import Path
from .cli import file_hash, write_json


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def sources():
    root=Path(__file__).parent
    names=('matching_v3.py','detectors_v3.py','pipeline_v3.py','v3_artifacts.py',
           'matching_v2.py','matching.py','text_regions.py','data.py','metrics.py','cli.py',
           'v2_evidence.py','v2_controls.py','supplemental.py')
    result={name:file_hash(root/name) for name in names}
    metric=root.parents[1]/'vendor/metric'
    for name in ('recodai_f1.py','provenance.json'):result['metric/'+name]=file_hash(metric/name)
    return result


def environment():
    result={}
    for package in ('numpy','scipy','scikit-learn','opencv-python-headless','opencv-python','torch','torchvision','ultralytics'):
        try:result[package]=importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:result[package]=None
    import cv2,platform
    result['cv2']=cv2.__version__;result['python']=platform.python_version()
    return result


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def guard_directory(directory, signature):
    directory=Path(directory);meta=directory/'metadata.json'
    if meta.exists():
        if read_json(meta)['signature']!=signature:
            raise ValueError(f'Configuration, sources or assets changed: preserve {directory} and choose another output directory.')
    elif directory.exists() and any(directory.iterdir()):
        raise FileExistsError(f'Nonempty directory without provenance: {directory}')
    directory.mkdir(parents=True,exist_ok=True)
    if not meta.exists():write_json(meta,{'signature':signature,'complete':False})
    return directory


def checked_record(path, signature):
    if not Path(path).exists():return None
    value=read_json(path)
    if value.get('signature')!=signature:raise ValueError(f'Stale V3 record: {path}')
    return value
