"""Explicit CPU-only prefetch/check of optional generic LightGlue weights."""
from pathlib import Path
import argparse
import json
import yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/hybrid.yaml"))
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if config.get("matching", {}).get("backend", "rootsift") != "lightglue":
        print("RootSIFT: no model weights required.")
        return
    import torch
    torch.set_num_threads(1)
    from forgery.matching import check_lightglue_cache, prefetch_lightglue
    result = check_lightglue_cache(config) if args.check_only else prefetch_lightglue(config)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
