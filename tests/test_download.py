"""Offline archive and API-contract checks; no Kaggle credentials or traffic."""

import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import zipfile

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "download_data.py"
spec = importlib.util.spec_from_file_location("download_data_under_test", SCRIPT)
download = importlib.util.module_from_spec(spec)
spec.loader.exec_module(download)


@pytest.fixture(autouse=True)
def isolated_listing_cache(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(download.time, "sleep", lambda seconds: None)


def make_archive(path, members):
    with zipfile.ZipFile(path, "w") as archive:
        for name, payload in members.items():
            archive.writestr(name, payload)
    return path


def install_fake_api(monkeypatch, api):
    # This replaces only the optional API transport; archive extraction and all
    # downloader decisions are the real implementation under test.
    package = ModuleType("kaggle")
    subpackage = ModuleType("kaggle.api")
    module = ModuleType("kaggle.api.kaggle_api_extended")
    module.KaggleApi = lambda: api
    for name, item in (("kaggle", package), ("kaggle.api", subpackage), ("kaggle.api.kaggle_api_extended", module)):
        monkeypatch.setitem(sys.modules, name, item)


class FakeKaggleApi:
    def __init__(self, pages):
        self.pages = iter(pages)
        self.list_calls = []
        self.download_calls = []
        self.auth_calls = 0

    def authenticate(self):
        self.auth_calls += 1

    def competition_list_files(self, competition, *, page_token=None, page_size=20):
        self.list_calls.append((competition, page_token, page_size))
        return next(self.pages)

    def competition_download_files(self, competition, *, path, quiet=True):
        self.download_calls.append((competition, path, quiet))
        make_archive(Path(path) / f"{competition}.zip", {
            "train_images/authentic/a.png": b"authentic-image",
            "train_images/forged/f.png": b"forged-image",
            "train_masks/f.npy": b"instance-mask",
            "test_images/hidden.png": b"not-labelled",
        })


def test_only_labelled_training_files_are_extracted(tmp_path):
    archive = make_archive(tmp_path / "data.zip", {
        "train_images/authentic/a.png": b"image",
        "train_images/forged/f.png": b"forged",
        "train_masks/f.npy": b"mask",
        "test_images/t.png": b"test",
        "supplemental_images/s.png": b"supplemental",
        "README.txt": b"metadata",
    })
    output = tmp_path / "raw"
    assert download.extract_training(archive, output) == 3
    assert (output / "train_images/authentic/a.png").read_bytes() == b"image"
    assert (output / "train_masks/f.npy").read_bytes() == b"mask"
    assert not (output / "test_images").exists()
    assert not (output / "supplemental_images").exists()
    assert not (output / "README.txt").exists()


def test_existing_training_file_is_never_replaced(tmp_path):
    archive = make_archive(tmp_path / "data.zip", {"train_masks/f.npy": b"new"})
    output = tmp_path / "raw"
    target = output / "train_masks/f.npy"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"existing-data")
    with pytest.raises(FileExistsError, match="existing dataset file"):
        download.extract_training(archive, output)
    assert target.read_bytes() == b"existing-data"


@pytest.mark.parametrize("member", [
    "train_images/../../escape.bin",
    "train_images\\..\\..\\escape.bin",
    "train_images/../test_images/unlabelled.png",
])
def test_archive_traversal_and_training_prefix_escape_are_rejected(tmp_path, member):
    archive = make_archive(tmp_path / "data.zip", {member: b"unsafe"})
    with pytest.raises(ValueError):
        download.extract_training(archive, tmp_path / "raw")
    assert not (tmp_path / "escape.bin").exists()
    assert not (tmp_path / "raw/test_images/unlabelled.png").exists()


def test_archive_without_training_files_fails(tmp_path):
    archive = make_archive(tmp_path / "data.zip", {"test_images/t.png": b"test"})
    with pytest.raises(ValueError, match="no train_images"):
        download.extract_training(archive, tmp_path / "raw")


def test_list_only_and_archive_flags_cannot_extract_accidentally(tmp_path):
    archive = make_archive(tmp_path / "data.zip", {"train_masks/f.npy": b"mask"})
    output = tmp_path / "raw"
    with pytest.raises(SystemExit) as error:
        download.main(["--archive", str(archive), "--list-only", "--output-dir", str(output)])
    assert error.value.code == 2
    assert not output.exists()


def test_paginated_api_handles_camel_case_sizes_without_downloading(tmp_path, monkeypatch, capsys):
    gib = 1024 ** 3
    api = FakeKaggleApi([
        SimpleNamespace(files=[SimpleNamespace(name="train_images/authentic/a.png", totalBytes=gib)], next_page_token="next"),
        {"files": [{"name": "train_masks/f.npy", "total_bytes": 256}, {"name": "test_images/t.png", "size": 128}], "nextPageToken": ""},
    ])
    install_fake_api(monkeypatch, api)
    output = tmp_path / "raw"
    download.main(["--list-only", "--output-dir", str(output)])
    listing = json.loads(capsys.readouterr().out)
    assert listing["file_count"] == 3
    assert listing["labelled_training_GiB"] == pytest.approx((gib + 256) / gib)
    assert listing["listed_total_GiB"] == pytest.approx((gib + 384) / gib)
    assert api.list_calls == [(download.COMPETITION, None, 100), (download.COMPETITION, "next", 100)]
    assert not api.download_calls
    assert not output.exists()


def test_size_cap_prevents_download_and_destination_creation(tmp_path, monkeypatch):
    api = FakeKaggleApi([{"files": [{"name": "train_masks/f.npy", "totalBytes": 3 * 1024 ** 3}]}])
    install_fake_api(monkeypatch, api)
    output = tmp_path / "raw"
    with pytest.raises(SystemExit, match="exceeds --max-gb"):
        download.main(["--max-gb", "1", "--output-dir", str(output)])
    assert not api.download_calls
    assert not output.exists()


def test_unreliable_size_prevents_download(tmp_path, monkeypatch):
    api = FakeKaggleApi([{"files": [{"name": "train_masks/f.npy", "size": "unknown"}]}])
    install_fake_api(monkeypatch, api)
    with pytest.raises(SystemExit, match="reliable file sizes"):
        download.main(["--output-dir", str(tmp_path / "raw")])
    assert not api.download_calls


def test_download_writes_provenance_and_retains_archive(tmp_path, monkeypatch):
    api = FakeKaggleApi([{"files": [{"name": "train_masks/f.npy", "totalBytes": 1024}]}])
    install_fake_api(monkeypatch, api)
    output = tmp_path / "raw"
    download.main(["--output-dir", str(output)])
    assert len(api.download_calls) == 1
    assert (tmp_path / "archives" / f"{download.COMPETITION}.zip").is_file()
    provenance = json.loads((output / "download_provenance.json").read_text(encoding="utf-8"))
    assert provenance["extracted_files"] == 3
    assert provenance["competition"] == download.COMPETITION
    assert not (output / "test_images").exists()


def test_auth_failure_reports_environment_without_exposing_credentials(tmp_path, monkeypatch, capsys):
    secret = "KGAT_" + "a" * 32
    monkeypatch.setenv("KAGGLE_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("KAGGLE_API_TOKEN", secret)
    (tmp_path / "access_token").write_text(secret)
    api = FakeKaggleApi([])
    def fail():
        raise RuntimeError(f"private API detail {secret}")
    api.authenticate = fail
    install_fake_api(monkeypatch, api)
    with pytest.raises(SystemExit, match="safe diagnostics"):
        download.main(["--list-only"])
    output = capsys.readouterr().err
    assert secret not in output
    diagnostics = json.loads(output)
    assert diagnostics["error_type"] == "RuntimeError"
    assert diagnostics["access_token_file_nonempty"] is True
    assert diagnostics["KAGGLE_API_TOKEN_present"] is True


def test_missing_dependency_is_named_without_exception_message(monkeypatch, capsys):
    monkeypatch.delenv("KAGGLE_API_TOKEN", raising=False)
    download.report_auth_failure(ModuleNotFoundError("sensitive arbitrary message", name="kagglesdk"))
    output = capsys.readouterr().err
    assert "sensitive arbitrary message" not in output
    assert json.loads(output)["missing_module"] == "kagglesdk"


@pytest.mark.parametrize("status", [400, 401, 403, 404, 429])
def test_listing_failure_reports_http_status_and_redacted_server_message(tmp_path, monkeypatch, capsys, status):
    from requests import HTTPError, Response
    secret = "KGAT_" + "b" * 32
    monkeypatch.setenv("KAGGLE_API_TOKEN", secret)
    monkeypatch.setenv("KAGGLE_CONFIG_DIR", str(tmp_path))
    api = FakeKaggleApi([])
    response = Response()
    response.status_code = status
    response.headers["Content-Type"] = "application/json"
    response._content = json.dumps({"message": f"Request refused {secret}"}).encode()
    def fail(*args, **kwargs):
        raise HTTPError(f"HTTP failure: Bearer {secret}", response=response)
    api.competition_list_files = fail
    install_fake_api(monkeypatch, api)
    with pytest.raises(SystemExit, match="safe diagnostics"):
        download.main(["--list-only"])
    output = capsys.readouterr().err
    assert secret not in output
    info = json.loads(output[output.index("{"):])
    assert info["stage"] == "list_competition_files"
    assert info["http_status"] == status
    assert info["server_message"] == "Request refused [REDACTED]"
    assert not api.download_calls


def test_completed_listing_is_reused_without_api_requests(tmp_path):
    cache = tmp_path / "listing.json"
    api = FakeKaggleApi([{"files": [{"name": "train_masks/a.npy", "totalBytes": 12}]}])
    first = download.list_files_cached(api, cache)
    assert download.list_files_cached(api, cache) == first
    assert len(api.list_calls) == 1


def test_rate_limit_resumes_last_successful_page_after_cooldown(tmp_path, monkeypatch):
    from requests import HTTPError, Response
    cache = tmp_path / "listing.json"
    monkeypatch.setattr(download.time, "time", lambda: 1000)
    first_page = {"files": [{"name": "a", "totalBytes": 1}], "next_page_token": "page-two"}
    response = Response()
    response.status_code = 429
    response.headers["Retry-After"] = "120"
    error = HTTPError("rate limit", response=response)
    api = FakeKaggleApi([first_page])
    calls = []
    def request(competition, **kwargs):
        calls.append(kwargs["page_token"])
        if len(calls) == 1:
            return first_page
        raise error
    api.competition_list_files = request
    with pytest.raises(HTTPError):
        download.list_files_cached(api, cache)
    download.record_rate_limit(error, cache)
    with pytest.raises(SystemExit, match="120 seconds"):
        download.load_listing_state(cache)
    monkeypatch.setattr(download.time, "time", lambda: 1121)
    resumed = FakeKaggleApi([{"files": [{"name": "b", "totalBytes": 2}]}])
    assert len(download.list_files_cached(resumed, cache)) == 2
    assert resumed.list_calls[0][1] == "page-two"


def test_cooldown_blocks_before_authentication(tmp_path, monkeypatch):
    cache = tmp_path / "cache.json"
    download.save_listing_state(cache, {"retry_not_before": download.time.time() + 300})
    api = FakeKaggleApi([])
    install_fake_api(monkeypatch, api)
    with pytest.raises(SystemExit, match="No API request"):
        download.main(["--list-only", "--listing-cache", str(cache)])
    assert api.auth_calls == 0


def test_retry_after_date_and_missing_header(monkeypatch):
    from requests import HTTPError, Response
    response = Response()
    response.status_code = 429
    response.headers["Retry-After"] = "Thu, 01 Jan 1970 00:20:00 GMT"
    monkeypatch.setattr(download.time, "time", lambda: 1000)
    error = HTTPError(response=response)
    assert download.retry_delay(error) == 201
    response.headers.clear()
    assert download.retry_delay(error) == 900
