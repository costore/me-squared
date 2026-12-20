import numpy as np
import pytest
from scripts import lash_surface as s


def test_full_density_curve_samples():
    p=np.stack([np.linspace(-1.,2.,6),np.linspace(0.,.7,6),np.sin(np.linspace(.2,.7,6))],axis=1)[None]
    times,dense=s.cardinal(p,9)
    assert dense.shape==(1,46,3)
    assert np.allclose(times[::9],np.arange(6))
    assert np.allclose(dense[:,::9],p)
    assert np.allclose(dense[:,:,0],times*.6-1.)
    with pytest.raises(ValueError):
        s.cardinal(p[:,:2],3)


def test_displacement_in_texel_centres_clamps_to_edge():
    texels=np.arange(4*8).reshape(4,8)
    uv=np.array([[.5/8,.5/4],[.5,.5],[1.,1.],[.001,.99]])
    assert np.allclose(s.sample(texels,uv),[0.,15.5,31.,24.])
    with pytest.raises(ValueError):
        s.sample(texels,uv+2.)


def test_differential_uv_map_on_canted_lid():
    xyz=np.array([[2.,9.,4.],[2.,10.,4.],[5.,9.,2.]])
    uv=np.array([[.1,.3],[.2,.3],[.1,.55]])
    hit=.5*xyz[0]+.25*xyz[1]+.25*xyz[2]
    point,j=s.frame(xyz,uv,hit)
    assert np.allclose(point,[.125,.3625])
    assert np.allclose((uv-point)@j+hit,xyz)
    with pytest.raises(ValueError):
        s.frame(xyz,np.zeros_like(uv),hit)
