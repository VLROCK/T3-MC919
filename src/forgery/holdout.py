"""Shared exclusive holdout consumption record for both experiment CLIs."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json


def claim_holdout(manifest, bundle):
    manifest, bundle = Path(manifest).resolve(), Path(bundle).resolve()
    marker = manifest.parent / ".holdout-used.json"
    if marker.exists():
        raise FileExistsError("Reserved test was already started. Preserve .holdout-used.json and investigate; do not tune on or repeat the holdout.")
    # Respect evaluations made by earlier versions that only kept a per-bundle
    # ledger. No images/masks are opened during this structural check.
    roots = {bundle.parent, manifest.parent.parent / "outputs"}
    for root in roots:
        if not root.is_dir():
            continue
        for ledger in root.rglob("*.test-used.json"):
            previous_bundle = ledger.with_name(ledger.name.removesuffix(".test-used.json"))
            if not previous_bundle.is_file():
                continue
            previous = json.loads(previous_bundle.read_text(encoding="utf-8"))
            used = json.loads(ledger.read_text(encoding="utf-8"))
            if used.get("status") in {"running", "complete"} and Path(previous.get("test_csv", "")).resolve() == manifest:
                raise FileExistsError("A legacy experiment already consumed this test partition.")
    with marker.open("x", encoding="utf-8") as stream:
        json.dump({"status": "running", "bundle": str(bundle),
                   "bundle_sha256": hashlib.sha256(bundle.read_bytes()).hexdigest(),
                   "started_utc": datetime.now(timezone.utc).isoformat()}, stream, indent=2)
    return marker
