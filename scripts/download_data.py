"""Download the official competition archive and extract labelled training files.

Requires Kaggle authentication and previously accepted competition rules. Run
--list-only first to inspect size. Credentials are never printed or persisted.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import os
import re
import shutil
import sys
import time
import zipfile
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path, PurePosixPath

COMPETITION = "recodai-luc-scientific-image-forgery-detection"


def retry_delay(exc):
    """Honor Retry-After; use a conservative 15-minute pause when absent."""
    value = getattr(getattr(exc, "response", None), "headers", {}).get("Retry-After")
    if value:
        try:
            return max(1, int(value))
        except ValueError:
            try:
                date = parsedate_to_datetime(value)
                if date.tzinfo is None:
                    date = date.replace(tzinfo=timezone.utc)
                return max(1, int(date.timestamp() - time.time()) + 1)
            except (ValueError, TypeError, OverflowError):
                pass
    return 900


def save_listing_state(path, state):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(state), encoding="utf-8")
    temporary.replace(path)


def load_listing_state(path):
    if path.exists():
        state = json.loads(path.read_text(encoding="utf-8"))
        remaining = state.get("retry_not_before", 0) - time.time()
        if remaining > 0:
            raise SystemExit(f"Kaggle cooldown active: wait {math.ceil(remaining)} seconds before retrying. No API request was made.")
        if state.get("competition") == COMPETITION and time.time() - state.get("created_at", 0) < 86400:
            return state
    return {"competition": COMPETITION, "created_at": time.time(), "files": [], "next_page_token": None, "complete": False}


def record_rate_limit(exc, path):
    if getattr(getattr(exc, "response", None), "status_code", None) != 429:
        return
    state = load_listing_state(path)
    delay = retry_delay(exc)
    state["retry_not_before"] = time.time() + delay
    save_listing_state(path, state)
    print(f"Kaggle rate limit: pause {delay} seconds. Successful listing pages were preserved; no automatic retry.", file=sys.stderr)


def list_files_cached(api, path):
    state = load_listing_state(path)
    while not state["complete"]:
        if state["files"]:
            time.sleep(2)
        page = api.competition_list_files(COMPETITION, page_token=state["next_page_token"], page_size=100)
        state["files"].extend({"name": field(item, "name", default=""), "total_bytes": field(item, "total_bytes", "totalBytes", "size")} for item in field(page, "files", default=[]))
        state["next_page_token"] = field(page, "next_page_token", "nextPageToken")
        state["complete"] = not bool(state["next_page_token"])
        save_listing_state(path, state)
    return state["files"]


def safe_error_text(value, config):
    """Redact local credentials before displaying bounded upstream errors."""
    secrets = [os.environ.get(name, "") for name in ("KAGGLE_API_TOKEN", "KAGGLE_TOKEN", "KAGGLE_KEY")]
    try:
        token_file = config / "access_token"
        if token_file.is_file() and token_file.stat().st_size <= 65536:
            secrets.append(token_file.read_text().strip())
        legacy_file = config / "kaggle.json"
        if legacy_file.is_file() and legacy_file.stat().st_size <= 65536:
            secrets.append(json.loads(legacy_file.read_text()).get("key", ""))
    except (OSError, ValueError, AttributeError):
        pass
    text = str(value)
    for secret in secrets:
        if isinstance(secret, str) and secret:
            text = text.replace(secret, "[REDACTED]")
    text = re.sub(r"(?i)KG[AR]T_[a-z0-9_-]+", "[REDACTED]", text)
    text = re.sub(r"(?i)(Bearer\s+)\S+", r"\1[REDACTED]", text)
    text = re.sub(r"(?i)([?&](?:token|key|api_key|access_token)=)[^&\s]+", r"\1[REDACTED]", text)
    return text[:800]


def report_auth_failure(exc, stage="authentication"):
    """Expose actionable diagnostics without printing credentials or API bodies."""
    versions = {}
    for name in ("kaggle", "kagglesdk"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "not installed"
    config = Path(os.environ.get("KAGGLE_CONFIG_DIR") or Path.home() / ".kaggle")
    info = {
        "python": sys.executable,
        "packages": versions,
        "error_type": type(exc).__name__,
        "stage": stage,
        "access_token_file_nonempty": (config / "access_token").is_file() and (config / "access_token").stat().st_size > 0,
        "legacy_credentials_file_exists": (config / "kaggle.json").is_file(),
        "KAGGLE_API_TOKEN_present": bool(os.environ.get("KAGGLE_API_TOKEN", "").strip()),
        "KAGGLE_USERNAME_and_KEY_present": bool(os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY")),
    }
    if isinstance(exc, ModuleNotFoundError):
        info["missing_module"] = exc.name
    else:
        info["error_detail"] = safe_error_text(exc, config)
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    if status is not None:
        info["http_status"] = int(status)
        info["response_content_type"] = getattr(response, "headers", {}).get("Content-Type", "")
        try:
            body = response.json()
            if isinstance(body, dict):
                message = body.get("message") or body.get("error") or body.get("detail")
                if message:
                    info["server_message"] = safe_error_text(message, config)
        except (ValueError, AttributeError):
            pass
    print(json.dumps(info, indent=2), file=sys.stderr)


def select_training_member(name):
    parts = PurePosixPath(name.replace("\\", "/")).parts
    return bool(parts) and ".." not in parts and parts[0] in {"train_images", "train_masks"}


def extract_training(archive: Path, output: Path):
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    count = 0
    with zipfile.ZipFile(archive) as zipped:
        for member in zipped.infolist():
            if member.is_dir() or not select_training_member(member.filename):
                continue
            destination = (output / member.filename.replace("\\", "/")).resolve()
            if not destination.is_relative_to(output):
                raise ValueError(f"Archive member escapes destination: {member.filename}")
            # Archive symlinks are never materialized; bytes are written as regular files.
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists():
                raise FileExistsError(f"Refusing to replace existing dataset file: {destination}")
            with zipped.open(member) as source, destination.open("wb") as target:
                shutil.copyfileobj(source, target, length=1024 * 1024)
            count += 1
    if not count:
        raise ValueError("Archive contained no train_images/ or train_masks/ files.")
    return count


def field(value, *names, default=None):
    for name in names:
        item = value.get(name) if isinstance(value, dict) else getattr(value, name, None)
        if item is not None:
            return item
    return default


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--max-gb", type=float, default=5.0, help="Maximum listed uncompressed size; explicit cap before downloading")
    parser.add_argument("--listing-cache", type=Path, default=Path(".cache/kaggle/competition-files.json"), help="Preserves successful pages and cooldown; completed listing reused for 24 hours")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--list-only", action="store_true")
    mode.add_argument("--archive", type=Path, help="Extract an archive already downloaded from Kaggle; no credentials required")
    args = parser.parse_args(argv)
    if args.max_gb <= 0:
        parser.error("--max-gb must be positive")
    if args.archive:
        with zipfile.ZipFile(args.archive) as zipped:
            selected_size = sum(info.file_size for info in zipped.infolist() if select_training_member(info.filename))
        if selected_size > args.max_gb * 1024**3:
            raise SystemExit("Training archive exceeds --max-gb; inspect before explicitly increasing the cap.")
        print(f"Extracted {extract_training(args.archive, args.output_dir)} training files.")
        return
    load_listing_state(args.listing_cache)  # Enforce cooldown before token introspection or other API calls.
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        api.authenticate()
    except (Exception, SystemExit) as exc:
        record_rate_limit(exc, args.listing_cache)
        report_auth_failure(exc)
        raise SystemExit("Kaggle client initialization failed (safe diagnostics above). Check .venv dependencies and Kaggle authentication. Never share your token or credential files.") from None
    try:
        files = list_files_cached(api, args.listing_cache)
    except Exception as exc:
        record_rate_limit(exc, args.listing_cache)
        report_auth_failure(exc, stage="list_competition_files")
        raise SystemExit("Could not list competition files (safe diagnostics above). No download was started.") from None
    if not files:
        raise SystemExit("Kaggle returned no files; download was not started.")
    sizes = [field(file, "total_bytes", "totalBytes", "size") for file in files]
    if any(size is None or not isinstance(size, (int, float)) for size in sizes):
        raise SystemExit("Kaggle did not provide reliable file sizes; download was not started. Use a manually downloaded --archive.")
    total = int(sum(sizes))
    training = int(sum(size for file, size in zip(files, sizes) if select_training_member(field(file, "name", default=""))))
    listing = {"competition": COMPETITION, "file_count": len(files), "listed_total_GiB": total / 1024**3, "labelled_training_GiB": training / 1024**3, "note": "One bulk archive download; only train_images/ and train_masks/ are extracted. Supplemental and Kaggle test data are not indexed or used."}
    print(json.dumps(listing, indent=2), flush=True)
    if args.list_only:
        return
    if total > args.max_gb * 1024**3:
        raise SystemExit("Listed dataset exceeds --max-gb. Inspect the listing before explicitly increasing the cap.")
    if (args.output_dir / "train_images").exists() or (args.output_dir / "train_masks").exists():
        raise SystemExit("Dataset destination already contains training data; use it directly or choose another output directory.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(args.output_dir).free < 2.2 * total:
        raise SystemExit("Insufficient free space for archive plus extracted training data.")
    archive_dir = args.output_dir.parent / "archives"
    archive_dir.mkdir(parents=True, exist_ok=True)
    try:
        api.competition_download_files(COMPETITION, path=str(archive_dir), quiet=False)
    except Exception as exc:
        record_rate_limit(exc, args.listing_cache)
        report_auth_failure(exc, stage="download_competition_files")
        raise SystemExit("Official download failed (safe diagnostics above); no dataset was indexed.") from None
    archive = archive_dir / f"{COMPETITION}.zip"
    count = extract_training(archive, args.output_dir)
    (args.output_dir / "download_provenance.json").write_text(json.dumps({**listing, "extracted_files": count}, indent=2), encoding="utf-8")
    print(f"Extracted {count} labelled training files to {args.output_dir}. Archive retained at {archive}.")


if __name__ == "__main__":
    main()
