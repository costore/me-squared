import numpy as np
import pytest
from scripts import plica_light as p


def test_opposing_pose_targets_real_asymmetric_eye():
    pose=np.eye(4)
    pose[:3,3]=[-.072,-.32,.041]
    right=np.array([-.031,-.078,.029])
    left=np.array([.032,-.081,.028])
    other=p.opposite(pose,right,left)
    assert np.isclose(np.linalg.det(other[:3,:3]),1.)
    assert np.allclose(other[:3,3]-left,[.041,-.242,.012])
    assert np.allclose(p.opposite(other,left,right),pose)
    with pytest.raises(ValueError):
        p.opposite(pose,right,right)


def test_measurement_tracks_geometry_and_both_contact_polarities():
    x=np.linspace(110,132,84)
    y=np.arange(54.,138.)
    points=np.c_[x,y]
    dx=np.arange(235)[None,:]-(np.arange(212)[:,None]-54.)*22/83-110
    shot=lambda w:np.repeat((41.+8.*np.tanh(dx/w))[:,:,None],3,axis=-1).astype('f')
    fast,slow=[p.measure(shot(w),points,1.,[0,0,235,212]) for w in (.5,9.)]
    assert fast['peak']>2.3*slow['peak']
    assert abs(slow['span']-fast['span'])<1.
    assert p.measure(shot(.5)[:,::-1].copy(),np.c_[234.-x,y],1.,[0,0,235,212])['peak']==pytest.approx(fast['peak'],rel=.012)
    with pytest.raises(ValueError):
        p.measure(shot(.5),points[:2],1.,[0,0,235,212])


def test_gates_need_motion_and_real_tissue_preservation():
    status=dict(peak=.56,rough=.75,span=1.03,outer=.36,film=.18)
    assert p.safe(status)
    for k,v in [('peak',.999),('span',.09),('rough',1.44),('film',7),('outer',8.)]:
        assert not p.safe(dict(status,**{k:v}))
