import numpy as np
import pytest
from scripts import stubble as s


class Wall:
    def distance(self,p):
        n=np.zeros_like(p)
        n[...,2]=1.
        return p[...,2],n


def test_exit_is_taken_at_the_intersection_and_not_at_the_first_cv():
    p=np.array([[[.1,0.,-.2],[.4,0.,.4],[1.,0.,.3]]])
    r=np.array([[.041,.035,.019]])
    contact=s.contacts(p,r,Wall())
    assert np.allclose(contact['xyz'],[[.2,0.,0.]])
    assert np.allclose(contact['radius'],[.039])
    assert np.allclose(contact['tangent'],[[1.,0.,0.]])
    assert contact['repeat']==0
    with pytest.raises(ValueError,match='endpoints'):
        s.contacts(p+1.,r,Wall())


def test_disentangle_exact_stacks_with_minimal_local_motion():
    t=np.linspace(0.,1.,11)
    a=np.c_[t*.1,1.13*t,.49*t-.096]
    p=np.stack([a,a,a+[.01,0.,0.],a+[1.7,0.,0.]])
    r=np.full(p.shape[:2],.041)
    p2,log=s.separate(p,r,Wall(),s.OPT)
    assert log['initial']['collisions']==3 and log['final']['collisions']==0
    assert np.array_equal(p2[-1],p[-1]) and np.array_equal(p2[:,-1],p[:,-1])
    assert .065<log['max_mm']<.20
    assert np.allclose(p2[:,:,2],p[:,:,2])
    assert np.allclose(p2,s.separate(p,r,Wall(),s.OPT)[0])


def test_no_hair_softening_when_no_conflict():
    p=np.array([[[.1,0.,-.1],[.4,0.,.4],[1.,0.,.3]]])
    seg=np.stack([p[0],p[0]+[0.,3.,0.]])
    r=np.full(seg.shape[:2],.07)
    p2,log=s.separate(seg,r,Wall(),s.OPT)
    assert log['passes']==0 and log['initial']['collisions']==0
    assert np.array_equal(seg,p2)
