import numpy as np
import pytest
from scripts import pale_fibres as p


def strips():
    y,x=np.mgrid[:36,:60]
    g=np.arange(8,55,9.)
    paths=np.stack([np.broadcast_to(g[:,None],(len(g),9)),
                   np.broadcast_to(np.linspace(3.,31.,9),(len(g),9))],axis=-1)
    value=np.ones(len(paths))
    return x,y,paths,value


def test_partition_only_follows_actual_centre_lines():
    x,y,curves,weight=strips()
    weight[-1]=0.
    ids,B=p.partition(curves,weight,x.shape,1.)
    assert np.array_equal(ids,np.arange(5))
    assert B.shape==(x.size,len(ids))
    assert B.min()>=0.
    rows=B.sum(1).A.ravel().reshape(x.shape)
    assert np.isclose(rows[10,8],1.)
    assert rows[10,53]==0.
    assert rows[10,0]==0.


def test_bounded_recovery_and_masked_pixels_do_not_change_solution():
    x,y,curves,w=strips()
    controls=np.array([.08,.3,.4,.65,.83,.92])
    ids,B=p.partition(curves,w,x.shape,1.)
    goal=(B@controls).reshape(x.shape)
    a=np.full(x.shape,.31)
    b=a+.19*(B.sum(1).A.ravel().reshape(x.shape)>0.)
    valid=(x+y)%5!=3
    target=a+.19*goal
    z,log=p.estimate(B,a,b,target,valid,1.)
    assert np.max(abs(z-controls))<.065 and log['after']<log['before']*.18
    target[~valid]=.01
    other,_=p.estimate(B,a,b,target,valid,1.)
    assert np.allclose(z,other,atol=1.e-8)
    with pytest.raises(ValueError):
        p.estimate(B,a,a,target,valid,1.)


def test_weak_highlights_only_and_no_mask_leakage():
    w=np.array([0.,.2,.8,.69,0.])
    fitted=np.array([.1,.55,1.])
    ids=np.array([1,2,3])
    for gain in [.35,.82,1.65]:
        q=p.propose(w,ids,fitted,gain)
        assert np.all(q<=w+1.e-6) and np.all(q>=0.) and q[3]>q[1]
        assert q[0]==0 and q[-1]==0
