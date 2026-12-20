"""A branch which resets the parent must not accidentally become a linear chain."""
import pytest
from scripts import replay_trials as v


def test_decisions_explicitly_record_the_source_and_fallback_for_each_branch():
    chain,branch=v.roster()
    assert chain[0]==('lower_tuft','p225_patch') and chain[-1]==('fornix','p233_fornix')
    assert branch==[('canthal_transfer','p234_canthus')]
    ids=chain+branch
    assert len(ids)==len({name for key,name in ids})
    assert len(ids)==len({key for key,name in ids})


def test_accepted_status_agrees_with_scene_and_recomputed_result():
    origin='p220_vestibule'
    scene='p234_canthus'
    step=dict(initial=origin,best=scene,local_gate=True,skipped=[])
    obs=dict(parent=origin,accepted=True,local_improved=True)
    res=dict(selected=scene,renders=1,recheck=dict(local_passed=True,global_passed=True))
    assert v.check(origin,scene,step,obs,res)==scene
    for field in [dict(best=origin),dict(initial=scene),dict(skipped=['failed'])]:
        with pytest.raises(ValueError):
            v.check(origin,scene,dict(step,**field),obs,res)
    with pytest.raises(ValueError):
        v.check(origin,scene,step,dict(obs,accepted=False),res)
    assert v.check(origin,scene,dict(step,best=origin),dict(obs,accepted=False,local_improved=False),
            dict(res,selected=origin,recheck=dict(local_passed=False,global_passed=True)))==origin
