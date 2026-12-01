"""Regression for the login-node SIGILL before any V3 job was submitted."""
import importlib.util
import importlib.metadata
from pathlib import Path
from types import SimpleNamespace
import warnings

import pytest

ROOT=Path(__file__).resolve().parents[1]


@pytest.fixture
def preflight():
    spec=importlib.util.spec_from_file_location('v3_preflight_test',ROOT/'scripts/v3_preflight.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def test_missing_runtime_stops_before_native_import(preflight,monkeypatch):
    def version(name):
        if name=='polars-runtime-compat':raise importlib.metadata.PackageNotFoundError(name)
        return '1.44.2'
    monkeypatch.setattr(preflight.importlib.metadata,'version',version)
    monkeypatch.setattr(preflight.importlib,'import_module',lambda name:pytest.fail('Native import must not be attempted'))
    with pytest.raises(RuntimeError,match='setup_matching_v3.sh'):preflight.check_polars_runtime()


def test_mismatched_runtime_stops_before_native_import(preflight,monkeypatch):
    monkeypatch.setattr(preflight.importlib.metadata,'version',lambda name:'1.44.2' if name=='polars' else '1.43.0')
    monkeypatch.setattr(preflight.importlib,'import_module',lambda name:pytest.fail('Native import must not be attempted'))
    with pytest.raises(RuntimeError,match='mismatch'):preflight.check_polars_runtime()


def test_cpu_warning_is_an_error_before_native_load(preflight,monkeypatch):
    monkeypatch.setattr(preflight.importlib.metadata,'version',lambda name:'1.44.2')
    def loader(name):
        warnings.warn_explicit('Missing required CPU features',RuntimeWarning,
            filename='polars/_cpu_check.py',lineno=271,module='polars._cpu_check')
        pytest.fail('Incompatible native code would have been reached')
    monkeypatch.setattr(preflight.importlib,'import_module',loader)
    with pytest.raises(RuntimeError,match='incompatible'):preflight.check_polars_runtime()


def test_compatible_runtime_selected_over_inherited_setting(preflight,monkeypatch):
    monkeypatch.setattr(preflight.importlib.metadata,'version',lambda name:'1.44.2')
    monkeypatch.setenv('POLARS_FORCE_PKG','32')
    series=SimpleNamespace(sum=lambda:'sum');frame=SimpleNamespace(select=lambda expr:SimpleNamespace(item=lambda:6))
    fake=SimpleNamespace(DataFrame=lambda data:frame,col=lambda name:series)
    def loader(name):
        assert preflight.os.environ['POLARS_FORCE_PKG']=='compat'
        return fake
    monkeypatch.setattr(preflight.importlib,'import_module',loader)
    preflight.check_polars_runtime()
