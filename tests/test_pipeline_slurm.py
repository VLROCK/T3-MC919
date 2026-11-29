"""Shared-cluster contracts for the proposed pipeline; never submit real jobs."""
from pathlib import Path
import os
import re
import shutil
import subprocess

import numpy as np
import pandas as pd
from PIL import Image
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def _directives(name):
    result = {}
    for line in (ROOT / "slurm" / name).read_text(encoding="utf-8").splitlines():
        if line.startswith("#SBATCH --"):
            key, value = line[len("#SBATCH --"):].split("=", 1)
            result[key] = value
    return result


def test_pipeline_reserves_gpu_only_in_neural_and_explicit_final_jobs():
    for name in ("prepare", "train", "analyze", "final"):
        job = _directives(f"pipeline_{name}.sbatch")
        assert job["nodes"] == job["ntasks"] == "1"
        assert int(job["cpus-per-task"]) <= 4
        assert job["mem"] == "16G"
        assert not {"exclusive", "nodelist", "array"}.intersection(job)
        if name in {"prepare", "analyze"}:
            assert not {"gres", "gpus", "gpus-per-node", "gpus-per-task"}.intersection(job)
        else:
            assert job["gres"] == "gpu:1"
    cpu = _directives("pipeline_final_cpu.sbatch")
    assert cpu["cpus-per-task"] == "4" and cpu["mem"] == "16G"
    assert not {"gres", "gpus", "gpus-per-node", "gpus-per-task"}.intersection(cpu)
    wrapper = (ROOT/"slurm/submit_pipeline_final.sh").read_text(encoding="utf-8")
    assert '"$mode" == classical' in wrapper and "pipeline_final_cpu.sbatch" in wrapper


def test_pipeline_reuses_best_checkpoint_probabilities_on_cpu_and_keeps_final_explicit():
    train = (ROOT / "slurm/pipeline_train.sbatch").read_text(encoding="utf-8")
    prepare = (ROOT / "slurm/pipeline_prepare.sbatch").read_text(encoding="utf-8")
    analyze = (ROOT / "slurm/pipeline_analyze.sbatch").read_text(encoding="utf-8")
    final = (ROOT / "slurm/pipeline_final.sbatch").read_text(encoding="utf-8")
    assert "--branch classical --device cpu" in prepare
    assert "--from-neural-cache" in analyze and '"$PIPELINE_OUT/dino/validation_probabilities"' in analyze
    assert "calibrated.json" in analyze and "--allow-diagnostic" in analyze
    for job in (train, prepare, analyze):
        assert not re.search(r"-m\s+forgery\.pipeline_cli\s+final-test\b", job)
    assert "PIPELINE_BUNDLE:?" in final and "PIPELINE_FINAL_OUT:?" in final
    assert re.search(r"-m\s+forgery\.pipeline_cli\s+final-test\b", final)
    assert not re.search(r"-m\s+forgery\.pipeline_cli\s+calibrate\b", train)
    config = yaml.safe_load((ROOT / "configs/dino.yaml").read_text(encoding="utf-8"))
    assert config["training"]["probability_dtype"] == "float32"
    assert config["training"]["workers"] <= 4
    common = (ROOT / "slurm/common.sh").read_text(encoding="utf-8")
    assert "export HF_HUB_OFFLINE=1" in common
    assert "export HF_DATASETS_OFFLINE=1" in common


def test_classical_cache_cpu_request_reaches_optional_lightglue_backend(tmp_path, monkeypatch):
    """CPU stages must not auto-select an unallocated visible GPU."""
    from forgery.data import _sha256, _pixel_sha256
    from forgery.evidence import cache_evidence
    from forgery import matching
    root = tmp_path / "data"; root.mkdir()
    pixels = np.full((16, 24, 3), 25, dtype=np.uint8)
    image = root / "one.png"; Image.fromarray(pixels).save(image)
    manifest = tmp_path / "val.csv"
    pd.DataFrame([{"image_id": "one", "case_id": "one", "group_id": "g1", "image_path": "one.png",
                   "mask_path": "", "mask_sha256": "", "label": 0, "height": 16, "width": 24,
                   "sha256": _sha256(image), "pixel_sha256": _pixel_sha256(pixels), "split": "val"}]).to_csv(manifest, index=False)
    received = []
    def spy(rgb, config):
        received.append(config.copy())
        return [], {}
    monkeypatch.setattr(matching, "detect_matches", spy)
    config = {"matching": {"backend": "lightglue", "lightglue_device": "auto"}}
    with pytest.raises(ValueError, match="[Cc][Pp][Uu]|cpu"):
        cache_evidence(root, manifest, config, tmp_path / "invalid", "classical", device="cpu")
    assert not received
    fixed = {"matching": {"backend": "lightglue", "lightglue_device": "cpu"}}
    # This test spies on device routing, independently of the optional library
    # and real public model cache. Weight verification is a separate contract.
    weights = tmp_path / "generic-weights.pth"
    weights.write_bytes(b"generic-model-fixture")
    monkeypatch.setattr(matching, "check_lightglue_cache", lambda config: {
        "path": str(weights), "sha256": _sha256(weights), "generic_pretraining": True})
    cache_evidence(root, manifest, fixed, tmp_path / "cache", "classical", device="cpu")
    assert received[0]["lightglue_device"] == "cpu"
    assert config["matching"]["lightglue_device"] == "auto", "Do not mutate the caller's config"


@pytest.fixture(scope="module")
def usable_pipeline_bash():
    candidates = [os.environ.get("FORGERY_BASH")]
    if os.name == "nt":
        candidates += [r"C:\Program Files\Git\bin\bash.exe", r"C:\Program Files\Git\usr\bin\bash.exe"]
    candidates.append(shutil.which("bash"))
    for candidate in candidates:
        if not candidate or not Path(candidate).is_file():
            continue
        try:
            result = subprocess.run([candidate, "--version"], capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            continue
        if result.returncode == 0:
            return candidate
    pytest.skip("No functioning Bash runtime; MSYS may be blocked by the Windows sandbox.")


@pytest.mark.parametrize("filename", ["submit_pipeline.sh", "pipeline_prepare.sbatch", "pipeline_train.sbatch",
                                     "pipeline_analyze.sbatch", "pipeline_final.sbatch", "pipeline_final_cpu.sbatch", "submit_pipeline_final.sh"])
def test_pipeline_shell_syntax(filename, usable_pipeline_bash):
    result = subprocess.run([usable_pipeline_bash, "-n", (ROOT / "slurm" / filename).as_posix()],
                            capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr


def _fake_project(tmp_path):
    project = tmp_path / "pipeline project with spaces"
    for folder in ("slurm", "scripts", "configs", ".venv/bin", "fakebin", "data/raw/train_images", "data/raw/train_masks", "splits"):
        (project / folder).mkdir(parents=True)
    shutil.copyfile(ROOT / "slurm/submit_pipeline.sh", project / "slurm/submit_pipeline.sh")
    for name in ("dino", "hybrid"):
        shutil.copyfile(ROOT / "configs" / f"{name}.yaml", project / "configs" / f"{name} config.yaml")
    for name in ("train", "val", "test", "manifest"):
        (project / "splits" / f"{name}.csv").write_text("image_id,split\n", encoding="utf-8")
    (project / "splits/split_metadata.json").write_text("{}", encoding="utf-8")
    for script in ("cache_weights.py", "cache_matching_weights.py"):
        (project / "scripts" / script).write_text("# Fake Python never executes this.\n", encoding="utf-8")
    python = project / ".venv/bin/python"
    python.write_text('''#!/usr/bin/env bash
set -euo pipefail
printf '%s\\0' "$@" >> "$FAKE_PYTHON_LOG"
printf '\\n' >> "$FAKE_PYTHON_LOG"
if [[ "${FAKE_PREFETCH_FAIL:-0}" == 1 && "$*" == *cache_weights.py* ]]; then exit 9; fi
''', encoding="utf-8", newline="\n")
    python.chmod(0o755)
    scheduler = project / "fakebin/sbatch"
    scheduler.write_text('''#!/usr/bin/env bash
set -euo pipefail
counter=100
if [[ -f "$FAKE_SBATCH_STATE" ]]; then read -r counter < "$FAKE_SBATCH_STATE"; fi
counter=$((counter+1))
printf '%s\\n' "$counter" > "$FAKE_SBATCH_STATE"
printf '%s\\0' "$@" >> "$FAKE_SBATCH_LOG"
printf '\\n' >> "$FAKE_SBATCH_LOG"
if [[ "${FAKE_FAIL_AT:-0}" == "$counter" ]]; then exit 1; fi
printf '%s;fake-cluster\\n' "$counter"
''', encoding="utf-8", newline="\n")
    scheduler.chmod(0o755)
    cancel = project / "fakebin/scancel"
    cancel.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$*" >> "$FAKE_SCANCEL_LOG"\n', encoding="utf-8", newline="\n")
    cancel.chmod(0o755)
    environment = {**os.environ, "PATH": str(project / "fakebin") + os.pathsep + os.environ.get("PATH", ""),
                   "PYTHON_BIN": python.as_posix(), "FAKE_PYTHON_LOG": (project / "python.bin").as_posix(),
                   "FAKE_SBATCH_STATE": (project / "scheduler.state").as_posix(),
                   "FAKE_SBATCH_LOG": (project / "scheduler.bin").as_posix(),
                   "FAKE_SCANCEL_LOG": (project / "cancel.log").as_posix(),
                   "PARTITION": "test-partition", "ACCOUNT": "test-account", "PIPELINE_TRAIN_TIME": "00:10:00",
                   "DATA_ROOT": (project / "data/raw").as_posix(), "SPLIT_DIR": (project / "splits").as_posix(),
                   "DINO_CONFIG": "configs/dino config.yaml", "HYBRID_CONFIG": "configs/hybrid config.yaml",
                   "PIPELINE_OUT": (project / "outputs/proposed run").as_posix()}
    return project, environment


def _calls(path):
    return [[value.decode("utf-8") for value in line.split(b"\x00") if value] for line in Path(path).read_bytes().splitlines()]


def test_fake_pipeline_chain_prefetches_then_submits_cpu_gpu_cpu(tmp_path, usable_pipeline_bash):
    project, env = _fake_project(tmp_path)
    env["SKIP_PREFETCH"] = "1"
    result = subprocess.run([usable_pipeline_bash, (project / "slurm/submit_pipeline.sh").as_posix()],
                            env=env, capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr
    python_calls = _calls(env["FAKE_PYTHON_LOG"])
    assert len(python_calls) >= 2
    backbone = next(c for c in python_calls if "scripts/cache_weights.py" in c)
    matching = next(c for c in python_calls if "scripts/cache_matching_weights.py" in c)
    assert "--check-only" in backbone and "--check-only" in matching
    assert "configs/dino config.yaml" in backbone and "configs/hybrid config.yaml" in matching
    jobs = _calls(env["FAKE_SBATCH_LOG"])
    assert [x[-1] for x in jobs] == ["slurm/pipeline_prepare.sbatch", "slurm/pipeline_train.sbatch", "slurm/pipeline_analyze.sbatch"]
    assert not any(x.startswith("--dependency=") for x in jobs[0])
    assert "--dependency=afterok:101" in jobs[1]
    assert "--dependency=afterok:102" in jobs[2]
    assert "--time=00:10:00" in jobs[1]
    for job in jobs:
        assert "--account=test-account" in job and "--partition=test-partition" in job
        assert "--export=ALL" in job
    assert "prepare=101 dino=102 analysis=103" in result.stdout
    assert "squeue -j 101,102,103" in result.stdout


def test_prefetch_failure_never_allocates_scheduler_resources(tmp_path, usable_pipeline_bash):
    project, env = _fake_project(tmp_path)
    env["FAKE_PREFETCH_FAIL"] = "1"
    env.pop("SKIP_PREFETCH", None)
    result = subprocess.run([usable_pipeline_bash, (project / "slurm/submit_pipeline.sh").as_posix()],
                            env=env, capture_output=True, text=True, timeout=20)
    assert result.returncode != 0
    assert not Path(env["FAKE_SBATCH_LOG"]).exists()


def test_failed_pipeline_submission_stops_downstream_jobs(tmp_path, usable_pipeline_bash):
    project, env = _fake_project(tmp_path)
    env["FAKE_FAIL_AT"] = "102"
    result = subprocess.run([usable_pipeline_bash, (project / "slurm/submit_pipeline.sh").as_posix()],
                            env=env, capture_output=True, text=True, timeout=20)
    assert result.returncode != 0
    jobs = _calls(env["FAKE_SBATCH_LOG"])
    assert len(jobs) == 2
    assert jobs[-1][-1] == "slurm/pipeline_train.sbatch"
    assert not any("pipeline_analyze.sbatch" in job for job in jobs)


def test_calibrated_experiment_cannot_be_resubmitted(tmp_path, usable_pipeline_bash):
    project, env = _fake_project(tmp_path)
    existing = Path(env["PIPELINE_OUT"]) / "calibration/calibrated.json"
    existing.parent.mkdir(parents=True)
    existing.write_text("{}", encoding="utf-8")
    result = subprocess.run([usable_pipeline_bash, (project / "slurm/submit_pipeline.sh").as_posix()],
                            env=env, capture_output=True, text=True, timeout=20)
    assert result.returncode != 0
    assert not Path(env["FAKE_SBATCH_LOG"]).exists()
