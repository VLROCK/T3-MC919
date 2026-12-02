from pathlib import Path
import shutil
import subprocess
import pytest
from test_pipeline_slurm import _directives, _fake_project, _calls, usable_pipeline_bash

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('name', ['v4_cpu.sbatch', 'v4_gpu.sbatch'])
def test_shared_cluster_resource_contract(name):
    args = _directives(name)
    assert args['nodes'] == args['ntasks'] == '1'
    assert args['cpus-per-task'] == '4' and args['mem'] == '32G'
    assert not {'exclusive', 'nodelist'}.intersection(args)
    if 'gpu' in name: assert args['gres'] == 'gpu:1'
    else: assert 'gres' not in args


@pytest.mark.parametrize('path', ['slurm/submit_v4.sh', 'slurm/v4_cpu.sbatch', 'slurm/v4_gpu.sbatch', 'scripts/setup_v4.sh'])
def test_shell_syntax(path, usable_pipeline_bash):
    result = subprocess.run([usable_pipeline_bash, '-n', (ROOT / path).as_posix()], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr


def test_serial_dependencies_and_failed_submission_cleanup(tmp_path, usable_pipeline_bash):
    for fail in (False, True):
        project, env = _fake_project(tmp_path / str(fail))
        shutil.copyfile(ROOT / 'slurm/submit_v4.sh', project / 'slurm/submit_v4.sh')
        if fail: env['FAKE_FAIL_AT'] = '102'
        result = subprocess.run([usable_pipeline_bash, (project / 'slurm/submit_v4.sh').as_posix()], env=env,
                                capture_output=True, text=True, timeout=30)
        calls = _calls(env['FAKE_SBATCH_LOG'])
        if fail:
            assert result.returncode != 0 and len(calls) == 2
            assert Path(env['FAKE_SCANCEL_LOG']).read_text().strip() == '101'
        else:
            assert result.returncode == 0, result.stderr
            assert len(calls) == 9
            assert '--array=0-7%1' in calls[5]
            for i in range(1, 9): assert f'--dependency=afterok:{101 + i - 1}' in calls[i]
            assert calls[0][-1] == calls[6][-1] == calls[8][-1] == 'slurm/v4_cpu.sbatch'
            assert all('--kill-on-invalid-dep=yes' in call for call in calls[1:])
    assert 'holdout' not in (ROOT / 'slurm/submit_v4.sh').read_text()
