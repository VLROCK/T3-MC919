"""Cache generic public backbones on the headnode before offline GPU jobs."""
from __future__ import annotations
import argparse
import gc
import json
import os
from pathlib import Path
import yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", nargs="+", type=Path, default=[Path("configs/cnn.yaml"), Path("configs/vit.yaml")])
    parser.add_argument("--check-only", action="store_true", help="Require a complete existing Hugging Face cache; do not download.")
    args = parser.parse_args()
    if args.check_only:
        # Set before importing torch/timm/HF so the hub honors this switch.
        os.environ["HF_HUB_OFFLINE"] = "1"
    else:
        os.environ["HF_HUB_OFFLINE"] = "0"
    from forgery.neural import build_model
    import torch
    torch.set_num_threads(1)
    for path in args.configs:
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        try:
            model = build_model(config, pretrained=True)
        except Exception as exc:
            print(json.dumps({"config": str(path), "stage": "public_backbone_cache",
                              "error_type": type(exc).__name__,
                              "offline_check": args.check_only}), flush=True)
            raise SystemExit(
                "Public backbone is unavailable. For DINOv3, visit its model card, accept applicable "
                "terms if requested, and run `hf auth login` locally on the headnode. Keep credentials "
                "outside the repository. Retry this script with network access before submitting jobs. "
                "configs/dino_v2.yaml is an explicit alternative; changing backbones requires its own run."
            ) from None
        print(f"Public weights {'verified offline' if args.check_only else 'cached'} for {path}: {config['model']}", flush=True)
        del model
        gc.collect()


if __name__ == "__main__":
    main()
