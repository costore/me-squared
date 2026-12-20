import numpy as np
from scipy.spatial.transform import Rotation
import pytest
from scripts import incident_aim as a,window_transport as wt


def test_so3_matches_measured_yaw_and_preserves_colored_energy():
    r,c=12,32
    grid=np.random.default_rng(6).random((r,c,3))
    yaw=np.arange(c)*2*np.pi/c
    work=Rotation.from_euler('z',yaw).as_matrix()
    goal=wt.rotate(grid)
    calc=a.sweep(grid,work)
    assert calc.shape==goal.shape
    assert np.allclose(calc,goal,atol=2.e-6)
    test=a.sweep(grid,Rotation.random(9,random_state=115).as_matrix())
    assert np.allclose(test.sum(0),grid.sum((0,1)),rtol=2.e-6)
    with pytest.raises(ValueError):
        a.sweep(grid,-work)
    with pytest.raises(ValueError):
        a.sweep(-grid,work)


def test_rotate_a_window_to_an_overhead_position():
    rays=wt.directions(30,56)
    light=np.zeros((30,56,3))
    peak=np.argmin(rays[:,1])
    light.reshape(-1,3)[peak]=1.
    a0=Rotation.from_euler('x',[np.pi/2]).as_matrix()
    samples=a.sweep(light,a0)
    v=samples[:,0,0]@rays
    assert v[2]>.963 and abs(v[1])<.1


def test_angular_validation_not_reused_during_fit():
    source=np.random.default_rng(99).uniform(.04,.52,(128,3))
    val=np.arange(128)%4==0
    rig=source[:,None,:]*np.array([.6,1.1,1.3])[None,:,None]
    g=a.dials(rig,source,~val)
    source[val]*=.6
    h=a.dials(rig,source,~val)
    assert np.array_equal(h,g)
    assert np.allclose(g[:,0],1./np.array([.6,1.1,1.3]))
    assert np.allclose(g[:,1:4],1.)
    with pytest.raises(ValueError):
        a.dials(rig,source,val&False)
