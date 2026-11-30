"""Explicit public ImageNet-weight prefetch, before requesting a cluster GPU."""
import argparse
from pathlib import Path
import torch
from forgery.cli import file_hash, read_config, write_json
from forgery.ssl_lejepa import build_encoder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/lejepa.yaml"))
    parser.add_argument("--output", type=Path, default=Path(".cache/lejepa/resnet18_imagenet.pt"))
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    config = read_config(args.config)
    torch.set_num_threads(1)
    if args.output.exists():
        saved = torch.load(args.output, map_location="cpu", weights_only=True)
        metadata = read_config(args.output.with_suffix(".json"))
        if metadata.get("sha256") != file_hash(args.output) or saved.get("kind") != "generic_resnet18_imagenet" or saved.get("backbone") != config["model"]["backbone"]:
            raise ValueError("Cached generic initialization changed; preserve it and inspect.")
        model = build_encoder(config, pretrained=False)
        model.load_state_dict(saved["encoder_state"], strict=True)
    elif args.check_only:
        raise FileNotFoundError("Run scripts/cache_lejepa_weights.py with internet on the headnode first.")
    else:
        model = build_encoder(config, pretrained=True).cpu()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"kind": "generic_resnet18_imagenet", "backbone": config["model"]["backbone"],
                    "encoder_state": model.state_dict()}, args.output)
        write_json(args.output.with_suffix(".json"), {"sha256": file_hash(args.output),
                   "generic_pretraining": "ImageNet-1k", "backbone": config["model"]["backbone"],
                   "source": "https://huggingface.co/timm/resnet18.a1_in1k"})
    print(f"Generic SSL initialization verified: {args.output}")


if __name__ == "__main__":
    main()
