"""A rigid, shared reflection environment must explain both eyes."""
from copy import deepcopy
import numpy as np
import pytest
from scripts import nested_turn as t


def test_single_bounded_world_transform():
    base=[.17,0.,.31]
    angle=[-1.,3.,5.]
    applied=t.rotation(base,angle)
    assert np.allclose(applied,np.array(base)+np.deg2rad(angle))
    assert angle==[-1.,3.,5.]
    for bad in [[32.,0.,0.],[0.,4.],[1.,np.nan,0.]]:
        with pytest.raises(ValueError):
            t.rotation(base,bad)


def test_turn_changes_only_environment_energy_not_fill():
    rng=np.random.default_rng(78)
    lighting=rng.uniform(.03,.27,(11,18,3,6))
    before=lighting.sum(-1)+.14
    room=lighting[...,0]
    after=room*.51
    current,data=t.transfer(before,lighting,after)
    assert np.allclose(current,before-room+after)
    assert np.allclose(data[...,0],after)
    assert np.array_equal(data[...,1:],lighting[...,1:])
    assert not np.shares_memory(data,lighting)
    with pytest.raises(ValueError):
        t.transfer(before,lighting,after*.0-1.)


def test_exposures_share_an_unchanged_lens_and_only_one_world_turn():
    s={k:i for i,k in enumerate(['gamma','exposure','lens','matrix','view','placement','device'])}
    record=dict(s)
    assert t.same_camera(s,record)
    for key in s:
        copy=dict(s)
        copy[key]=88
        assert not t.same_camera(s,copy)


def test_calibration_only_selects_render_proposals_by_training_error():
    def row(n,i,a,b):
        return dict(turn=n,index=i,predicted=dict(fit=[dict(loss=a),dict(loss=b)],held=[]))
    trial=[row(0,0,1.,1.),row(0,1,.96,.94),row(1,1,.58,1.05),
           row(1,2,.94,.92),row(2,1,.99,.96)]
    assert t.nominate(trial,2)==[0,3,1]
    assert t.nominate([trial[0],trial[2]],2)==[0]
    assert t.nominate([*trial,deepcopy(trial[3])],4)==[0,3,1,4]


def test_each_reconstruction_must_improve_both_eyes_for_qualification():
    def pair(a,b):
        return {k:[{m:v for m in t.light.OPT['guard']} for v in (a,b)] for k in ('fit','held')}
    seed=pair(1.,1.)
    assert t.qualify([seed,pair(.75,1.03)]) is None
    assert t.qualify([seed,pair(.85,.96),pair(.88,.89)])==2
    almost=pair(.82,.80)
    almost['held'][1]['white']=1.055
    assert t.qualify([seed,almost,pair(.84,.83)])==2


def test_direction_tests_register_actual_camera_only():
    recipe=dict(native=[1280,1707],box=[407,732,943,824])
    x=t.window(recipe,False)
    y=t.window(recipe,True)
    assert x['resolution']==recipe['native'] and max(y['resolution'])==4096
    assert np.allclose(x['border'],y['border'],atol=.001)
    bad=dict(recipe,box=[0,100,1444,200])
    with pytest.raises(ValueError):
        t.window(bad,True)


def test_angle_estimate_matches_calibration_without_changing_integrated_fill():
    rng=np.random.default_rng(86)
    world=rng.uniform(.27,.6,(25,27,3))
    ambient=rng.uniform(.1,.2,(25,27,3))
    hdr=t.component(world,ambient)
    assert np.allclose(hdr,world-ambient)
    with pytest.raises(ValueError):
        t.component(world,ambient+1.)


def test_save_a_failed_change_for_review_without_making_it_eligible():
    assert t.inspection(dict(passed=False,index=None,screened=[0,25,18]))==1
    assert t.inspection(dict(passed=False,index=3,screened=[0,12,35,7]))==3
    with pytest.raises(t.light.Unavailable):
        t.inspection(dict(passed=False,index=None,screened=[0]))
    with pytest.raises(ValueError):
        t.inspection(dict(passed=True,index=None,screened=[0,21]))


def test_full_frame_similarity_cannot_hide_failed_reflections():
    before=dict(identity_cosine=.851,render_landmarks={'mean_px':2.4},
                regions={'eyes':{'delta_e76':5.81},'skin':{'delta_e76':3.1}})
    after=dict(before,identity_cosine=.889,
               regions={'eyes':{'delta_e76':5.61},'skin':{'delta_e76':3.08}})
    assert t.full_frame(True,before,after,1.004)
    assert not t.full_frame(False,before,after,1.004)
    assert not t.full_frame(True,before,after,1.081)
