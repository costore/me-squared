"""Spatially budgeted concentration of existing brow arcs, without replacing roots."""
import numpy as np
import pytest
from scripts import brow_distribution as d


def test_grouped_projection_is_conserved_and_caps_are_respected():
    m=np.array([.21,.2,.3,.8,.1,.2,.1])
    h=np.array([.032,.076,.015,.042,.062,.073,.028])
    label=np.array([2,2,2,3,3,3,3])
    score=np.array([-.2,1.8,.3,.13,.62,.31,-1.1])
    gain=d.balance(m,h,label,score,.08)
    assert np.all(gain*h<=.080000001) and np.all(gain>=.3)
    assert np.allclose(np.bincount(label,m*gain),np.bincount(label,m),rtol=1.e-7)
    assert gain[0]<gain[1] and gain[0]<gain[2] and gain[-1]<gain[-2]
    assert np.allclose(d.balance(m,h,label,0.*score,.08),1.)
    with pytest.raises(ValueError):
        d.balance(m,h,label,score,.06)


def test_brow_contrast_depends_only_on_supported_strokes():
    from scipy.sparse import csc_matrix
    rng=np.random.default_rng(41)
    y,x=np.mgrid[:50,:76]
    w=(x%3!=0).astype(float)
    im=rng.normal(.5,.015,w.shape)
    im[5:-5,25]=.18
    im[5:-5,49]=.84
    A=csc_matrix(np.stack([((x==i)&(y>=5)&(y<45)).ravel() for i in (25,49,18,26)],axis=1).astype(float))
    t=d.stroke(A,im,w,1.)
    assert t[0]>.56 and t[1]<-.56 and t[2]==0.
    im[w==0]=.13
    assert np.allclose(t,d.stroke(A,im,w,1.))
