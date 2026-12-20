"""The frontal crop cannot directly prescribe strand widths behind the visible edge."""
import numpy as np
import pytest
from scripts import temple_blend as b


def section():
    d=np.array([-46.,-24.,-20.,-9.,-3.1,-3.1,-3.1])
    w=np.array([1.,1.,1.,1.,1.,0.,1.])
    r=np.full((7,5),.039,dtype='f')*np.linspace(1.,.24,5,dtype='f')
    p=np.zeros((*r.shape,3),dtype='f')
    p[:,:,0]=-63.-np.linspace(0,1,5)
    p[:,:,1]=62.-np.linspace(0,.2,5)
    p[-1,:,1]+=45.
    return p,r,d,w,np.full(len(d),-.23)


def test_passes_exactly_through_zero_option_and_keeps_roots():
    p,r,*rest=section()
    q,s=b.blend(p,r,*rest,b.OPT['modes'][0])
    assert np.array_equal(p,q) and np.array_equal(r,s)
    for mode in b.OPT['modes'][1:]:
        q,s=b.blend(p,r,*rest,mode)
        assert np.array_equal(p[:,0],q[:,0])
        assert np.array_equal(p[[0,5,6]],q[[0,5,6]])
        assert np.array_equal(r[[0,5,6]],s[[0,5,6]])
        assert np.max(np.linalg.norm(q-p,axis=2))<=b.OPT['max_shift_mm']+1.e-5
        assert np.allclose(s/s[:,:1],r/r[:,:1]) and np.all(s>0.)


def test_fitted_residual_cannot_thin_the_side():
    p,r,d,w,response=section()
    mode=[.47,.19,.02,.08,.29,.056]
    _,a=b.blend(p,r,d,w,response,mode)
    _,c=b.blend(p,r,d,w,-response,mode)
    assert np.array_equal(a[:3],c[:3]) and a[2,0]>r[2,0]
    assert a[4,0]<c[4,0]<r[4,0]
    for bad in (mode[:-1],[*mode[:-1],.5],[*mode[:-1],np.nan]):
        with pytest.raises(ValueError):
            b.blend(p,r,d,w,response,bad)


def test_same_untouched_profile_guard():
    from scripts.temple_taper import GRADE
    for k in ['guard','shade','reduction','max_change','tip']:
        assert b.OPT[k]==GRADE[k]
    assert b.OPT['angular']['seed']!=GRADE['angular']['seed']
