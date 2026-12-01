from pathlib import Path
import shutil
import subprocess
import pytest
from test_pipeline_slurm import _directives,_fake_project,_calls,usable_pipeline_bash

ROOT=Path(__file__).resolve().parents[1]


def test_v3_shared_cluster_budget():
    for name in ('v3_cpu.sbatch','v3_gpu.sbatch'):
        d=_directives(name)
        assert d['nodes']==d['ntasks']=='1' and d['cpus-per-task']=='4' and d['mem']=='16G'
        assert not {'exclusive','nodelist'}.intersection(d)
        if name=='v3_cpu.sbatch':assert 'gres' not in d
        else:assert d['gres']=='gpu:1'


@pytest.mark.parametrize('filename',['slurm/submit_v3.sh','slurm/v3_cpu.sbatch','slurm/v3_gpu.sbatch','scripts/setup_matching_v3.sh'])
def test_v3_bash_syntax(filename,usable_pipeline_bash):
    r=subprocess.run([usable_pipeline_bash,'-n',(ROOT/filename).as_posix()],capture_output=True,text=True,timeout=10)
    assert r.returncode==0,r.stderr


def test_serial_submission_and_failed_submit_cleanup(tmp_path,usable_pipeline_bash):
    for fail in (False,True):
        project,env=_fake_project(tmp_path/str(fail));script=project/'slurm/submit_v3.sh'
        shutil.copyfile(ROOT/'slurm/submit_v3.sh',script)
        if fail:env['FAKE_FAIL_AT']='103'
        r=subprocess.run([usable_pipeline_bash,script.as_posix()],env=env,capture_output=True,text=True,timeout=30)
        jobs=_calls(env['FAKE_SBATCH_LOG'])
        if fail:
            assert r.returncode!=0 and len(jobs)==3
            assert Path(env['FAKE_SCANCEL_LOG']).read_text().strip()=='101 102'
        else:
            assert r.returncode==0,r.stderr
            assert len(jobs)==6
            for index,job in enumerate(jobs[1:],1):assert f'--dependency=afterok:{100+index}' in job
            assert '--array=0-6%1' in jobs[4] and '--kill-on-invalid-dep=yes' in jobs[5]
            assert all('--partition=test-partition' in job and '--account=test-account' in job for job in jobs)
