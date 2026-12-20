import json,sys
import pytest


def test_monitor_keeps_resource_records_even_on_failure(tmp_path):
    from scripts.runtime import execute
    log=tmp_path/'smoke.log'
    ok=execute([sys.executable,'-c','print(7)'],log,'probe')
    assert ok['returncode']==0 and ok['elapsed_s']>0
    assert ok['peak_rss_bytes']>0 and 'peak_gpu' in ok
    assert '7' in log.read_text()
    with pytest.raises(RuntimeError):
        execute([sys.executable,'-c','raise SystemExit(23)'],log,'failure')
    assert json.loads(log.with_suffix('.stats.json').read_text())['returncode']==23


def test_loop_prefers_best_and_stops_at_no_gain():
    from scripts.feedback import update_search,stop_reason
    state=dict(rounds=[],best=None,stalled=0,rejected=0,elapsed_s=0.)
    cfg=dict(min_improvement=.003,patience=2,max_rounds=7,time_minutes=5)
    def advance(i,loss,cos):
        row=dict(loss=loss,identity_cosine=cos,regions={'skin':{'delta_e76':7}},
                 render_landmarks={'mean_px':4.4})
        return update_search(state,'round_%02d'%i,row,1.,cfg)
    assert advance(0,.26,.65)['accepted']
    assert advance(1,.19,.73)['accepted']
    assert not advance(2,.18,.65)['accepted']
    assert not stop_reason(state,cfg)
    assert advance(3,.189999-.0002,.73)['accepted']
    assert state['best']=='round_03' and stop_reason(state,cfg)=='plateau'
    state.update(stalled=0,elapsed_s=500.)
    assert stop_reason(state,cfg)=='time_budget'
    state['elapsed_s']=0
    cfg['max_rounds']=4
    assert stop_reason(state,cfg)=='round_budget'


def test_graphics_slot_excludes_other_gpu_processes_and_releases_on_exception(tmp_path):
    import fcntl
    from scripts.runtime import graphics_slot
    lock=tmp_path/'global.lock'
    with pytest.raises(RuntimeError,match='recoverable'):
        with graphics_slot(lock):
            with lock.open('a') as peer:
                with pytest.raises(BlockingIOError):
                    fcntl.flock(peer,fcntl.LOCK_EX|fcntl.LOCK_NB)
            raise RuntimeError('recoverable error')
    with lock.open('a') as peer:
        fcntl.flock(peer,fcntl.LOCK_EX|fcntl.LOCK_NB)
