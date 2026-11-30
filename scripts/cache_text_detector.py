"""Explicit CPU-only prefetch/check for the optional generic DBNet text model."""
from pathlib import Path
import argparse
import json
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--model-path", type=Path, help="Explicit override, also persist this path in the experiment configuration.")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    matching = config.setdefault("matching", {})
    if matching.get("text_detector", "heuristic") != "opencv_db":
        print("Selected text detector does not require DBNet model weights.")
        return
    if args.model_path:
        matching["text_model_path"] = str(args.model_path)
    from forgery.text_regions import check_cached_text_model, prefetch_text_model
    info = check_cached_text_model(config) if args.check_only else prefetch_text_model(config)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
