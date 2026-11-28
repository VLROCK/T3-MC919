"""Submission-contract tests with a fake scheduler; never submit real jobs."""

import os
from pathlib import Path
import re
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[1]


def directives(path):
    result = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("#SBATCH --"):
            option, value = line[len("#SBATCH --"):].split("=", 1)
            result[option] = value
    return result


def test_resource_requests_are_bounded_and_cpu_jobs_reserve_no_gpu():
    for name in ("prepare", "classical", "train", "calibrate"):
        job = directives(ROOT / "slurm" / f"{name}.sbatch")
        assert job["nodes"] == "1"
        assert job["ntasks"] == "1"
        assert int(job["cpus-per-task"]) <= 4
        assert job["mem"] == "16G"
        assert "exclusive" not in job
        assert "nodelist" not in job
        if name in {"prepare", "classical", "calibrate"}:
            assert not {"gres", "gpus", "gpus-per-node", "gpus-per-task"}.intersection(job)
            if name == "calibrate":
                assert job["time"] == "02:00:00"
        else:
            assert job["gres"] == "gpu:1"
            assert job["array"] == "0-1%1"
    probe = directives(ROOT / "slurm/probe.sbatch")
    assert probe["gres"] == "gpu:1"
    assert probe["time"] == "00:02:00"


def test_probability_calibration_runs_outside_gpu_allocation():
    training = (ROOT / "slurm/train.sbatch").read_text(encoding="utf-8")
    calibration = (ROOT / "slurm/calibrate.sbatch").read_text(encoding="utf-8")
    assert not re.search(r"-m\s+forgery\s+calibrate\b", training)
    assert re.search(r"-m\s+forgery\s+calibrate\b", calibration)
    assert "for method in cnn vit" in calibration
    assert "validation_probabilities" in calibration


def test_environment_setup_has_no_training_command_or_scheduler_submission():
    text = (ROOT / "scripts/setup_cluster.sh").read_text(encoding="utf-8")
    commands = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
    assert not re.search(r"\bsbatch\b|\bsrun\b|-m\s+forgery\s+train\b", commands)


@pytest.fixture(scope="module")
def usable_bash():
    candidates = [os.environ.get("FORGERY_BASH")]
    if os.name == "nt":
        candidates.extend([r"C:\Program Files\Git\bin\bash.exe", r"C:\Program Files\Git\usr\bin\bash.exe"])
    candidates.append(shutil.which("bash"))
    for value in candidates:
        if not value or not Path(value).is_file():
            continue
        try:
            probe = subprocess.run([value, "--version"], capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            continue
        if probe.returncode == 0:
            return value
    pytest.skip("No functioning bash runtime (MSYS can be blocked by the Windows sandbox).")


@pytest.mark.parametrize("relative", [
    "scripts/setup_cluster.sh", "slurm/common.sh", "slurm/submit_all.sh",
    "slurm/prepare.sbatch", "slurm/classical.sbatch", "slurm/train.sbatch", "slurm/probe.sbatch", "slurm/calibrate.sbatch",
    "scripts/bootstrap_shared_python.sh", "slurm/check_environment.sbatch",
])
def test_shell_syntax(relative, usable_bash):
    command = [usable_bash, "-n", (ROOT / relative).as_posix()]
    result = subprocess.run(command, capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr


def fake_scheduler_project(tmp_path):
    project = tmp_path / "project with spaces"
    (project / "slurm").mkdir(parents=True)
    shutil.copyfile(ROOT / "slurm/submit_all.sh", project / "slurm/submit_all.sh")
    executable_dir = project / "fakebin"
    executable_dir.mkdir()
    scheduler = executable_dir / "sbatch"
    scheduler.write_text("""#!/usr/bin/env bash
set -euo pipefail
counter=100
if [[ -f "$FAKE_SBATCH_STATE" ]]; then read -r counter < "$FAKE_SBATCH_STATE"; fi
counter=$((counter+1))
printf '%s\\n' "$counter" > "$FAKE_SBATCH_STATE"
printf '%s\\0' "$@" >> "$FAKE_SBATCH_LOG"
printf '\\n' >> "$FAKE_SBATCH_LOG"
if [[ "${FAKE_FAIL_AT:-0}" == "$counter" ]]; then exit 1; fi
printf '%s;test-cluster\\n' "$counter"
""", encoding="utf-8", newline="\n")
    scheduler.chmod(0o755)
    log = project / "scheduler.bin"
    state = project / "scheduler.state"
    environment = {**os.environ, "PATH": str(executable_dir) + os.pathsep + os.environ.get("PATH", ""),
                   "FAKE_SBATCH_LOG": log.as_posix(), "FAKE_SBATCH_STATE": state.as_posix(),
                   "PARTITION": "test-partition", "ACCOUNT": "test-account", "TRAIN_TIME": "00:10:00"}
    return project, log, environment


def read_submissions(log):
    return [[argument.decode("utf-8") for argument in line.split(b"\x00") if argument]
            for line in log.read_bytes().splitlines()]


def test_submit_chain_is_sequential_and_uses_account_overrides(tmp_path, usable_bash):
    project, log, environment = fake_scheduler_project(tmp_path)
    result = subprocess.run([usable_bash, (project / "slurm/submit_all.sh").as_posix()], env=environment,
                            capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
    submitted = read_submissions(log)
    assert len(submitted) == 4
    assert [args[-1] for args in submitted] == ["slurm/prepare.sbatch", "slurm/classical.sbatch", "slurm/train.sbatch", "slurm/calibrate.sbatch"]
    assert not any(arg.startswith("--dependency=") for arg in submitted[0])
    assert "--dependency=afterok:101" in submitted[1]
    assert "--dependency=afterok:102" in submitted[2]
    assert "--dependency=afterok:103" in submitted[3]
    assert "--kill-on-invalid-dep=yes" in submitted[1]
    assert "--kill-on-invalid-dep=yes" in submitted[2]
    assert "--kill-on-invalid-dep=yes" in submitted[3]
    assert "--time=00:10:00" in submitted[2]
    for arguments in submitted:
        assert "--account=test-account" in arguments
        assert "--partition=test-partition" in arguments
        chdir = [argument.replace("\\", "/") for argument in arguments if argument.startswith("--chdir=")]
        # Git Bash represents a Windows drive as /c/... whereas pathlib uses
        # C:/...; both must preserve the entire project path as one argument.
        assert len(chdir) == 1 and chdir[0].endswith("/project with spaces")
    assert "prepare=101 classical=102 neural_array=103 calibrate=104" in result.stdout
    assert "squeue -j 101,102,103,104" in result.stdout
    assert (project / "logs").is_dir()


def test_submission_failure_does_not_submit_downstream_jobs(tmp_path, usable_bash):
    project, log, environment = fake_scheduler_project(tmp_path)
    environment["FAKE_FAIL_AT"] = "102"
    result = subprocess.run([usable_bash, (project / "slurm/submit_all.sh").as_posix()], env=environment,
                            capture_output=True, text=True, timeout=15)
    assert result.returncode != 0
    submitted = read_submissions(log)
    assert len(submitted) == 2
    assert all(args[-1] not in {"slurm/train.sbatch", "slurm/calibrate.sbatch"} for args in submitted)


def test_environment_probe_is_cpu_only_and_bounded():
    job = directives(ROOT / 'slurm/check_environment.sbatch')
    assert job['cpus-per-task'] == '1'
    assert job['mem'] == '2G'
    assert job['time'] == '00:05:00'
    assert 'gres' not in job and 'gpus' not in job


def shared_setup_project(tmp_path):
    project = tmp_path / 'shared project'
    scripts = project / 'scripts'
    scripts.mkdir(parents=True)
    for name in ('setup_cluster.sh', 'bootstrap_shared_python.sh'):
        shutil.copyfile(ROOT / 'scripts' / name, scripts / name)
    runtime = project / '.python/runtime'
    (runtime / 'bin').mkdir(parents=True)
    python = runtime / 'bin/python'
    python.write_text('''#!/usr/bin/env bash
set -euo pipefail
if [[ "$1" == -c ]]; then
  if [[ "$2" == *sys.base_prefix* ]]; then printf '%s\\n' "$FAKE_RUNTIME"; fi
elif [[ "$1" == -m && "$2" == venv ]]; then
  mkdir -p "$3/bin"
  cp "$0" "$3/bin/python"
else
  printf '%s\\n' "$*" >> "$FAKE_PYTHON_CALLS"
fi
''', encoding='utf-8', newline='\n')
    python.chmod(0o755)
    uv = project / '.bootstrap/uv/bin/uv'
    uv.parent.mkdir(parents=True)
    uv.write_text('''#!/usr/bin/env bash
set -euo pipefail
printf '%s\\n' "$*" >> "$FAKE_UV_CALLS"
if [[ "$1 $2" == 'python find' ]]; then printf '%s/bin/python\\n' "$FAKE_RUNTIME"; fi
''', encoding='utf-8', newline='\n')
    uv.chmod(0o755)
    environment = dict(os.environ)
    environment.pop('PYTHON_BIN', None)
    environment.update(FAKE_RUNTIME=runtime.as_posix(), FAKE_PYTHON_CALLS=(project/'python.log').as_posix(), FAKE_UV_CALLS=(project/'uv.log').as_posix())
    return project, environment


def test_setup_uses_shared_runtime_without_system_python_or_network(tmp_path, usable_bash):
    project, env = shared_setup_project(tmp_path)
    result = subprocess.run([usable_bash, (project/'scripts/setup_cluster.sh').as_posix()], env=env, capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
    assert (project/'.venv/bin/python').is_file()
    commands = (project/'uv.log').read_text()
    assert 'python install --no-bin 3.13' in commands
    assert 'python find --managed-python 3.13' in commands
    assert 'torch==2.11.0' in (project/'python.log').read_text()


def test_setup_preserves_existing_incompatible_environment(tmp_path, usable_bash):
    project, env = shared_setup_project(tmp_path)
    (project/'.venv/bin').mkdir(parents=True)
    old = project/'.venv/bin/python'
    old.write_text('#!/usr/bin/env bash\nprintf /usr\\n\n', encoding='utf-8', newline='\n')
    old.chmod(0o755)
    before = old.read_bytes()
    result = subprocess.run([usable_bash, (project/'scripts/setup_cluster.sh').as_posix()], env=env, capture_output=True, text=True, timeout=15)
    assert result.returncode != 0
    assert 'renaming' in result.stderr
    assert old.read_bytes() == before
    assert not (project/'python.log').exists()
