import numpy as np
import pytest
from scripts import iris_profile as i


def test_rotation_bracket_includes_the_pose_already_on_the_eye():
    cfg=dict(axis_shift_rad={'R':[.08,.022],'L':[-.11,.065]},
         detailed=dict(stroma=dict(active=dict(pitch_deg=[2.78,1.82]))))
    pose=i.current(cfg)
    assert pose['R']==pytest.approx([.08,.022+np.deg2rad(2.78)])
    assert pose['L']==pytest.approx([-.11,.065+np.deg2rad(1.82)])
    i.apply(cfg,[[.35,1.82],[-.64,.87]])
    for side,a in zip('RL',[[.35,1.82],[-.64,.87]]):
        assert i.current(cfg)[side]==pytest.approx(pose[side]+np.deg2rad(a))


def test_sector_loss_responds_to_displacement_even_with_wet_highlights():
    y,x=np.mgrid[:122,:242]
    pupil=np.array([117.,61.,26.])
    mask=((x-117.)/66.)**2+((y-61.)/36.)**2<1.
    mask&=y>=51
    def eye(shift):
        radius=np.hypot(x-117.,y-61.-shift)
        iris=.191-.159*np.clip(.54+(26.-radius)*.54,0.,1.)
        return np.tile(iris[...,None],(1,1,3)).astype('f')
    goal=eye(0.)
    goal[51:55,110:117]=.75
    shape=i.profile(goal,mask,pupil)
    real=i.measure(eye(.6),shape)
    for dy in [4.,-4.]:
        displaced=i.measure(eye(dy),shape)
        for key in ['fit','held','complete']:
            assert real[key]<.51*displaced[key]
    assert not set(shape['fit_rows'])&set(shape['held_rows'])
    assert len(shape['held_rows'])>5


def test_vergence_limits_prevent_incompatible_individual_optima():
    scores=np.array([[.23,.24],[.22,.20],[.14,.21],[.25,.16]])
    directions=[[0,0],[0.,1.],[.62,.83],[-.62,-2.8]]
    opt=dict(i.OPT,max_difference_deg=1.25,vergence_deg=[3.1,9.1])
    result=i.pair(scores,directions,[1.5,2.6],[-4.7,2.2],opt)
    assert result['indices']==[2,1]
    assert result['difference_deg']<=opt['max_difference_deg']
    assert 3.1<=result['vergence_deg']<=9.1


def test_occlusion_is_reported_instead_of_guessing_a_shift():
    with pytest.raises(ValueError,match='visible'):
        i.profile(np.zeros((35,61,3),'f'),np.zeros((35,61),bool),[31,18,13])
