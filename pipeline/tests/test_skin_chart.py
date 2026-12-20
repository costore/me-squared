import numpy as np
import pytest
from scripts import skin_chart as a


def grid(n):
    y,x=np.mgrid[:n,:n]
    faces=np.array([[i,i+1,i+1+n,i+n] for i in range(n*(n-1)) if (i+1)%n])
    return np.c_[x.ravel(),y.ravel()].astype(float),faces


def test_chart_preserves_real_world_dimensions_on_planar_skin():
    p,q=grid(12)
    v=np.c_[p,np.zeros(len(p))]
    init=p@np.array([[.8,.2],[-.1,1.1]])
    result=a.flatten(v,q,init,.0000002,65)
    pair=a.gradient(v,q)
    ratio,sign=a.stretch(pair[0],result)
    assert np.min(sign)>.997
    assert np.max(abs(ratio-1.))<.0003
    assert np.allclose(result.mean(0),init.mean(0),atol=.0001)


def test_bent_cheek_reduces_directional_distortion():
    p,q=grid(16)
    s=p[:,0]/10
    v=np.c_[10*np.sin(s),p[:,1],10*(1.-np.cos(s))]
    result=a.flatten(v,q,v[:,:2],.00002,120)
    lengths=np.linalg.norm(np.diff(result.reshape(16,16,2),axis=1),axis=-1)
    assert np.min(lengths)>.987
    assert np.max(lengths)<1.004
    with pytest.raises(ValueError):
        a.gradient(v,np.zeros_like(q))


def test_boundaries_protect_original_and_chart_has_no_mirrored_pits():
    pts,faces=grid(12)
    bad=np.zeros(len(faces),bool)
    bad[len(bad)//2]=True
    guard=a.fade(np.c_[pts,np.zeros(len(pts))],faces,bad,1.5)
    assert (guard[faces[bad]]==0.).all()
    assert guard.min()>=0. and guard.max()==pytest.approx(1.)
    assert (guard[:12]==0.).all()
    assert guard[26]>.95
