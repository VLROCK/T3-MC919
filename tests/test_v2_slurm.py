"""Scheduler simulation and bounded resource contracts; never submit real jobs."""
from pathlib import Path
import shutil
import subprocess

import pytest
from test_pipeline_slurm import _directives, _fake_project, _calls, usable_pipeline_bash

ROOT = Path(__file__).resolve().parents[1]
JOBS = ("v2_classical.sbatch", "v2_neural.sbatch", "v2_analyze.sbatch", "parity.sbatch", "lejepa.sbatch", "train_v2_optional.sbatch")


def test_v2_resource_budget_and_offline_reuse():
    for name in JOBS:
        d = _directives(name)
        assert d["nodes"] == d["ntasks"] == "1"
        assert int(d["cpus-per-task"]) <= 4 and d["mem"] == "16G"
        if name in {"v2_classical.sbatch", "v2_analyze.sbatch"}:
            assert "gres" not in d
        else:
            assert d["gres"] == "gpu:1"
    for name in JOBS[:3]:
        text = (ROOT/"slurm"/name).read_text()
        assert "final-test" not in text and "forgery train" not in text


@pytest.mark.parametrize("name", (*JOBS, "submit_v2.sh"))
def test_v2_shell_syntax(name, usable_pipeline_bash):
    result = subprocess.run([usable_pipeline_bash, "-n", (ROOT/"slurm"/name).as_posix()],
                            capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr


def test_v2_fake_submission_is_serial_and_cancels_only_own_jobs(tmp_path, usable_pipeline_bash):
    project, env = _fake_project(tmp_path)
    script = project/"slurm/submit_v2.sh"
    shutil.copyfile(ROOT/"slurm/submit_v2.sh", script)
    result = subprocess.run([usable_pipeline_bash, script.as_posix()], env=env,
                            capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr
    calls = _calls(env["FAKE_SBATCH_LOG"])
    assert len(calls) == 3
    assert calls[0][-1] == "slurm/v2_classical.sbatch"
    assert calls[1][-1] == "slurm/v2_neural.sbatch" and "--dependency=afterok:101" in calls[1]
    assert calls[2][-1] == "slurm/v2_analyze.sbatch" and "--dependency=afterok:102" in calls[2]
    assert "classical=101 neural=102 analyze=103" in result.stdout
    second, env = _fake_project(tmp_path/"failure")
    shutil.copyfile(ROOT/"slurm/submit_v2.sh", second/"slurm/submit_v2.sh")
    env["FAKE_FAIL_AT"] = "102"
    result = subprocess.run([usable_pipeline_bash, (second/"slurm/submit_v2.sh").as_posix()],
                            env=env, capture_output=True, text=True, timeout=20)
    assert result.returncode != 0
    assert len(_calls(env["FAKE_SBATCH_LOG"])) == 2
    assert Path(env["FAKE_SCANCEL_LOG"]).read_text().strip() == "101"
