"""Summarize measured branch timings, without claiming Kaggle throughput."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import statistics


def summarize(directory):
    path = Path(directory)/"index.csv"
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    values = sorted(float(row["inference_seconds"]) for row in rows)
    if not values or any(x < 0 for x in values):
        raise ValueError("Measured nonnegative inference times required.")
    return {"n_images": len(values), "mean_seconds": statistics.mean(values),
            "median_seconds": statistics.median(values), "p90_seconds": values[min(len(values)-1, int(.9*len(values)))],
            "max_seconds": max(values), "total_seconds": sum(values),
            "index_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment", type=Path, required=True)
    args = p.parse_args()
    rows = {}
    for split in ("val", "supplemental", "negative_control"):
        for branch in ("classical", "cnn", "vit", "dino"):
            path = args.experiment/"evidence"/split/branch
            if (path/"index.csv").is_file():
                rows[f"{split}/{branch}"] = summarize(path)
    payload = {"purpose": "measured_cluster_branch_timings_only", "branches": rows,
               "scope": "Recorded branch inference; excludes input I/O, RLE, model setup and scoring. Neural branches reuse classical layout.",
               "note": "Do not interpret these as Kaggle end-to-end throughput. Profile the selected portable package on Kaggle before submission."}
    target = args.experiment/"runtime_report.json"
    target.write_text(json.dumps(payload, indent=2)+"\n")
    print(target)


if __name__ == "__main__":
    main()
