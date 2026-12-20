import pytest
import numpy as np
from scripts import binocular_proof as g
from scripts import alt_stills as plates


def test_both_cameras_must_pass_and_use_the_same_mesh():
    def angle(*keys):
        return dict(accepted=['candidate'],measure={'candidate':{k:dict(passed=True) for k in keys}},
                    views={'candidate':{k:dict(asset='abc') for k in keys}})
    one=angle('R')
    both=angle('L','R')
    assert g.consensus('candidate',one,both)=='abc'
    both['views']['candidate']['L']['asset']='bcd'
    with pytest.raises(ValueError):
        g.consensus('candidate',one,both)
    with pytest.raises(ValueError):
        g.consensus('candidate',one,one)
    both=angle('L','R')
    both['measure']['candidate']['L']['passed']=False
    with pytest.raises(ValueError):
        g.consensus('candidate',one,both)


def test_change_only_camera_pose_and_focus():
    row={k:1 for k in plates.FIXED}
    pose=np.eye(4)
    guide=dict(focus=.25,pose=pose.tolist())
    frame=dict(row,camera_matrix=pose.tolist(),focus_m=.25,position_m=pose[:3,-1].tolist())
    assert g.other_camera(row,frame,guide)
    assert not g.other_camera(row,dict(frame,samples=2),guide)
    assert not g.other_camera(row,dict(frame,focus_m=.26),guide)
    assert not g.other_camera(row,dict(frame,position_m=[0.,.001,0.]),guide)
