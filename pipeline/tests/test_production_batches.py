import os
import pytest
from scripts import production_batches as render
from scripts.common import write,digest


def test_fill_missing_islands_without_touching_finished_neighbours():
    assert render.next_block([True,True,False,True,False,False,False],3)==[2,4,5]
    assert render.next_block([True,True],3)==[]
    with pytest.raises(ValueError):
        render.next_block([False],0)


def test_independent_jobs_restore_hip_after_fallback_and_back_off_on_repeated_faults():
    cfg=dict(max_fallbacks=2)
    assert render.backend('HIP',['GPU','CPU'],cfg)=='HIP'
    assert render.backend('HIP',['GPU','CPU','CPU'],cfg)=='CPU'
    assert render.backend('HIP',['CPU','GPU','CPU'],cfg)=='HIP'
    assert render.backend('CPU',[],cfg)=='CPU'
    previous=os.getenv('PORTRAIT_DEVICE')
    with pytest.raises(RuntimeError):
        with render.on('CPU'):
            assert os.getenv('PORTRAIT_DEVICE')=='CPU'
            raise RuntimeError('interrupted')
    assert os.getenv('PORTRAIT_DEVICE')==previous


def test_frames_are_invalidated_when_sample_budget_or_camera_changes(tmp_path):
    path=tmp_path/'0000.png'
    path.write_bytes(b'frame cache integrity test')
    cfg=dict(source_digest='origin',count=9,settings={'f_stop':7.1},resolution=[1058,594],
             fps=24,samples=35)
    info=dict(cfg,frame=0,sha256=digest(path),device='GPU')
    write(path.with_suffix('.json'),info)
    assert render.finished(tmp_path,cfg)==[True]+[False]*8
    assert not render.finished(tmp_path,dict(cfg,samples=33))[0]
    assert not render.finished(tmp_path,dict(cfg,settings={'f_stop':3.5}))[0]
    path.write_bytes(b'broken')
    assert not render.finished(tmp_path,cfg)[0]


def test_missing_batch_output_does_not_repeat_forever(tmp_path):
    with pytest.raises(ValueError):
        render.receipt(tmp_path,[0,1],[True,False],3)
    for j,d in enumerate(['GPU','CPU']):
        write(tmp_path/f'{j:03d}.json',dict(device=d))
    assert render.receipt(tmp_path,[0,1],[True,True],3)=='CPU'
    assert render.receipt(tmp_path,[0],[True,True],3)=='GPU'
