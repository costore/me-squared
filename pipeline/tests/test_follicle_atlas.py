import numpy as np
import pytest
from scripts import follicle_atlas as af


def fibre():
    return dict(uv=np.array([[.5,.5]]),tangent=np.array([[0.,0.,1.]]),
             radius=np.array([.03]),basis=np.array([[[4.22,0.,0.],[0.,4.22,0.]]]),
             normal=np.array([[0.,0.,1.]]),cosine=np.array([1.]))


def test_central_pore_width_and_seam():
    f=fibre()
    a=af.field(f,[0,0,1,1],[211,211])
    assert a.shape==(211,211,3) and a.dtype==np.float32
    centre=a[105,105]
    assert centre[0]>.6 and centre[1]<.1 and centre[2]>.8
    assert a[108,105,1]>.2 and a[108,105,0]<centre[0]
    assert a.min()>=0 and a.max()<=1.
    assert np.allclose(a[61,0],[0.,.5,0.])
    assert np.allclose(a,a.transpose(1,0,2))
    with pytest.raises(ValueError):
        af.field(f,[.49,.49,.61,.62],[211,211])


def test_oblique_grows_along_projected_shaft_and_does_not_change_peak():
    f=fibre()
    f['tangent'][0]=[.8,0.,.6]
    f['cosine'][0]=.6
    d=af.field(f,[0,0,1,1],[211,211])
    assert d[105,108,0]>d[108,105,0]
    f={k:np.repeat(v,4,axis=0) for k,v in f.items()}
    assert np.array_equal(d,af.field(f,[0,0,1,1],[211,211]))


def test_taper_never_migrates_tips_or_changes_orientation():
    arc=np.tile(np.linspace(0.,3.6,17),(3,1))
    bounds=af.multiplier(arc,np.array([.1,.15,.18]),.7,.44)
    assert np.allclose(bounds[:,0],.7) and np.allclose(bounds[:,5:],1.)
    assert np.all(np.diff(bounds,axis=1)>=0.)
    assert bounds[0,1]>bounds[2,1]
    with pytest.raises(ValueError):
        af.multiplier(arc,np.array([.1,.15,.18]),1.8,.22)


def test_cropped_projection_compensates_for_local_map():
    bounds=[.225,.695,.52,.738]
    uv=np.array([[.234901,.7001],[.51127,.73229]])
    local=af.map_uv(uv,bounds)
    assert np.allclose(local*[.295,.043]+[.225,.695],uv)
    assert np.all((local>.01)&(local<.99))
    with pytest.raises(ValueError):
        af.map_uv(uv+.2,bounds)
