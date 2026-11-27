"""Retrieve metric/recodai-f1 verbatim from Kaggle's public kernel API.

No score implementation is maintained here. The notebook and extracted code
are pinned by SHA-256; only Kaggle transport escaping is decoded when needed.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen

URL = "https://www.kaggle.com/api/v1/kernels/pull/metric/recodai-f1"


def fetch(output_dir: Path) -> None:
    request = Request(URL, headers={"User-Agent": "MC919-reproducible-baselines/0.1"})
    with urlopen(request, timeout=60) as response:
        payload = json.loads(response.read().decode("utf-8"))
    blob = payload["blob"]
    raw = blob.get("source") or blob.get("sourceNullable")
    notebook = json.loads(raw)
    cells = []
    transport_decoded = False
    for cell in notebook["cells"]:
        if cell.get("cell_type") != "code":
            continue
        source = cell["source"]
        if isinstance(source, list):
            source = "".join(source)
        try:
            ast.parse(source)
        except SyntaxError:
            # Kernel API may escape source a second time inside notebook JSON.
            source = source.encode("utf-8").decode("unicode_escape")
            ast.parse(source)
            transport_decoded = True
        cells.append(source)
    code = "\n\n".join(cells)
    for expected in ("def score(", "def rle_encode(", "def rle_decode(", "def oF1_score("):
        if expected not in code:
            raise ValueError(f"Official notebook is missing expected entry point: {expected}")
    output_dir.mkdir(parents=True, exist_ok=True)
    code_bytes = code.encode("utf-8")
    notebook_bytes = raw.encode("utf-8")
    target = output_dir / "recodai_f1.py"
    if target.exists() and target.read_bytes() != code_bytes:
        raise FileExistsError("Official metric changed; preserve the current version and review explicitly.")
    target.write_bytes(code_bytes)
    (output_dir / "recodai-f1.ipynb").write_bytes(notebook_bytes)
    metadata = {
        "source_url": "https://www.kaggle.com/code/metric/recodai-f1",
        "api_url": URL,
        "retrieved_utc": datetime.now(timezone.utc).isoformat(),
        "code_sha256": hashlib.sha256(code_bytes).hexdigest(),
        "notebook_sha256": hashlib.sha256(notebook_bytes).hexdigest(),
        "transport_escaping_decoded": transport_decoded,
        "kernel_metadata": payload.get("metadata", {}),
        "note": "Code cells extracted without algorithmic edits; transport escaping decoded only when needed.",
    }
    (output_dir / "provenance.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Official metric saved: {target}; sha256={metadata['code_sha256']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("vendor/metric"))
    fetch(parser.parse_args().output_dir)
