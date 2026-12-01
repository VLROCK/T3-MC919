from pathlib import Path
import shutil
import subprocess
import pytest
from test_pipeline_slurm import _directives,_fake_project,_calls,usable_pipeline_bash
ROOT=Path(__file__).resolve().parents[1]


def test_no_gpu_or_training_allocation():
    d=_directives('v31_cpu.sbatch')
    assert d['nodes']==d['ntasks']=='1' and d['cpus-per-task']=='4' and d['mem']=='16G'
    assert not {'gres','gpus','exclusive','nodelist'}.intersection(d)
    script=(ROOT/'slurm/submit_v31.sh').read_text()
    assert '--array="0-$((V31_SHARDS-1))%1"' in script
    assert 'train-panel' not in script and 'train-text' not in script


@pytest.mark.parametrize('name',['submit_v31.sh','v31_cpu.sbatch'])
def test_shell_syntax(name,usable_pipeline_bash):
    r=subprocess.run([usable_pipeline_bash,'-n',(ROOT/'slurm'/name).as_posix()],capture_output=True,text=True,timeout=10)
    assert r.returncode==0,r.stderr


def test_serial_cpu_chain_and_failed_submission_cleanup(tmp_path,usable_pipeline_bash):
    for failure in (False,True):
        project,env=_fake_project(tmp_path/str(failure));script=project/'slurm/submit_v31.sh'
        shutil.copyfile(ROOT/'slurm/submit_v31.sh',script)
        if failure:env['FAKE_FAIL_AT']='102'
        r=subprocess.run([usable_pipeline_bash,script.as_posix()],env=env,capture_output=True,text=True,timeout=30)
        calls=_calls(env['FAKE_SBATCH_LOG'])
        if failure:
            assert r.returncode!=0 and len(calls)==2 and Path(env['FAKE_SCANCEL_LOG']).read_text().strip()=='101'
        else:
            assert r.returncode==0,r.stderr
            assert len(calls)==3 and '--array=0-6%1' in calls[1]
            assert '--dependency=afterok:101' in calls[1] and '--dependency=afterok:102' in calls[2]
            assert all(call[-1]=='slurm/v31_cpu.sbatch' for call in calls)
