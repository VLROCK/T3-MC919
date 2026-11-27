"""Fetch the two public backbones before submitting offline GPU jobs (CPU only)."""
from __future__ import annotations
import argparse
import gc
import json
from pathlib import Path
import yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", nargs="+", type=Path, default=[Path("configs/cnn.yaml"), Path("configs/vit.yaml")])
    args = parser.parse_args()
    from forgery.neural import build_model
    import torch
    torch.set_num_threads(1)
    for path in args.configs:
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        model = build_model(config, pretrained=True)
        print(f"Public weights cached for {path}: {config['model']}", flush=True)
        del model
        gc.collect()


if __name__ == "__main__":
    main()
