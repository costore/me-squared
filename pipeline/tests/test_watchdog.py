"""Guard an idle HIP worker without treating progress as a timeout."""
import sys,time
import pytest
from scripts import runtime
from scripts.common import read


def test_stalled_render_child_terminates_and_reports_evidence(tmp_path):
    path=tmp_path/'stuck.log'
    cmd=[sys.executable,'-c','import time;print("Sample 1/10",flush=True);time.sleep(12)']
    start=time.monotonic()
    with pytest.raises(RuntimeError,match='stalled after'):
        runtime.execute(cmd,path,'test-stall',stall_seconds=.84)
    assert time.monotonic()-start<5.
    stats=read(path.with_suffix('.stats.json'))
    assert stats['stall_s']>=.84 and stats['returncode']!=0


def test_long_render_with_progress_is_retained(tmp_path):
    path=tmp_path/'advancing.log'
    cmd=[sys.executable,'-c','import time\nfor i in range(8):\n print(i,flush=True)\n time.sleep(.23)']
    row=runtime.execute(cmd,path,'test-advancing',stall_seconds=.84)
    assert row['returncode']==0 and not row.get('stall_s')


def test_retry_no_hip_slot_for_cpu(monkeypatch,tmp_path):
    log=tmp_path/'proof.log'
    monkeypatch.setenv('PORTRAIT_DEVICE','HIP')
    monkeypatch.setenv('PORTRAIT_HIP_STALL_SECONDS','240')
    calls=[]
    monkeypatch.setattr(runtime,"graphics_slot",runtime.nullcontext)
    def fake(cmd,target,name,env=None,stall_seconds=0):
        calls.append((target,name,(env or {}).get('PORTRAIT_DEVICE'),stall_seconds))
        if len(calls)==1:
            target.write_text('HIP device error')
            raise RuntimeError('GPU')
        return 'ok'
    monkeypatch.setattr(runtime,'execute',fake)
    assert runtime.blender('proof','render',log=log)=='ok'
    assert calls==[(log,'proof',None,240.),(log.with_suffix('.cpu.log'),'proof-cpu','CPU',0)]
