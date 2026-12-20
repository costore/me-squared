import numpy as np
import pytest
from scipy.sparse import csr_matrix
from scripts import pale_evidence as e


def case():
    y,x=np.mgrid[:62,:83]
    base=np.full(y.shape,.36)
    mask=np.stack([x==i for i in (17,33,48,67)],axis=-1).astype('d')
    truth=base+mask@[.13,0.,.064,.11]
    lit=base+mask@[.12,.115,.147,0.]
    weights=((x+y)%5!=2).astype('f')
    return base,lit,truth,csr_matrix(mask.reshape(-1,4)),weights


def test_unused_brilliance_is_suppressed():
    a,b,target,B,w=case()
    t,proof=e.fidelity(a,b,target,w,B,1.)
    assert t[0]>.86 and t[1]<.1 and .18<t[2]<.83 and t[3]==0.
    assert proof['responsive']==3


def test_no_hedging_toward_reserved_pixels():
    a,b,target,B,w=case()
    t,_=e.fidelity(a,b,target,w,B,1.)
    target[w==0.]=.96
    q,_=e.fidelity(a,b,target,w,B,1.)
    assert np.array_equal(q,t)
    with pytest.raises(ValueError):
        e.fidelity(a,a,target,w,B,1.)


def test_unverified_positions_and_weight_endpoints_stay_identical():
    base=np.zeros((5,11,3),'f')
    selected=base.copy()
    selected[:,1:,1]=.16
    s=np.array([0.,.05,.31,.5,1.])
    q,w=e.damp(base,selected,np.ones(5),s,.81)
    assert np.array_equal(q[:,0],base[:,0])
    assert np.array_equal(q[0],base[0]) and w[0]==0. and w.max()<=1.
    assert w[1]<w[3] and w[3]<w[4] and np.max(q)<=np.max(selected)
