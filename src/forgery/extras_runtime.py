"""Reuse the exact submitted V3.1 bundle; all new work lives outside frozen sources."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import zipfile

from .cli import file_hash
from .v3_artifacts import environment

ROOT = Path(__file__).resolve().parents[2]


def check_bundle(package):
    package = Path(package)
    if not package.is_file():
        raise FileNotFoundError(f'Use the previously submitted bundle: {package}')
    with zipfile.ZipFile(package) as archive:
        bundle = json.loads(archive.read('bundle.json'))
        if bundle.get('kind') != 'kaggle_matching_v31' or bundle['selection']['variant'] != 'selective':
            raise ValueError('Extras require the frozen V3.1 selective Kaggle bundle.')
        current = environment()
        for name in ('numpy', 'scipy', 'scikit-learn', 'cv2', 'ultralytics'):
            if current[name] != bundle['export_environment'][name]:
                raise ValueError(f'Use the evaluated cluster environment; {name} differs from the exported package.')
        for relative, expected in bundle['sha256'].items():
            if relative.startswith('src/forgery/') or relative.startswith('vendor/metric/') or relative == 'predict_kaggle_v31.py':
                local = ROOT / ('kaggle/' + relative if relative == 'predict_kaggle_v31.py' else relative)
                if file_hash(local) == expected:
                    continue
                if relative == 'vendor/metric/provenance.json' and hashlib.sha256(local.read_bytes().replace(b'\r\n', b'\n')).hexdigest() == expected:
                    continue
                raise ValueError(f'Production source differs from the submitted bundle: {relative}')
    return bundle


@contextmanager
def open_predictor(package, device):
    """Verify every artifact, then load the original detector and selected-only runner."""
    with tempfile.TemporaryDirectory(prefix='t3-extras-') as temporary:
        root = Path(temporary).resolve()
        with zipfile.ZipFile(package) as archive:
            for relative in archive.namelist():
                if not (root / relative).resolve().is_relative_to(root):
                    raise ValueError('Unsafe bundle archive path.')
            archive.extractall(root)
        spec = importlib.util.spec_from_file_location('extras_submitted_runner', root / 'predict_kaggle_v31.py')
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        bundle = runner.verify_package(root)
        from .detectors_v3 import LayoutPredictor
        from .matching_v31 import configuration
        chosen = bundle['selection']
        cfg = configuration(chosen['effective_matching'])
        if cfg != chosen['effective_matching']:
            raise ValueError('Frozen matching configuration changed.')
        layout = LayoutPredictor(root / 'model/panel', root / 'model/text', chosen['source_config'], device)
        if layout.provenance != chosen['source_models']:
            raise ValueError('Wrong layout checkpoints.')
        class Predictor:
            def __call__(self, image):
                regions = layout(image)
                masks, _ = runner.predict_masks(image, regions, cfg)
                return masks, regions
        predictor = Predictor()
        predictor.layout = layout
        predictor.bundle = bundle
        predictor.device = device
        yield predictor
