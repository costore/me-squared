import numpy as np
import pytest
from scripts import microrelief as m


def test_spectrum_distinguishes_grain_from_exposure_and_slope():
    y,x=np.mgrid[:150,:180].astype('f')
    diffuse=.15+x/620+y/600
    detail=diffuse*(1.+.02*np.cos(x*2)*np.sin(y))
    a,b,c=[m.spectrum(q) for q in (diffuse,detail,detail*.8)]
    assert b[0]>a[0]*100
    np.testing.assert_allclose(b,c,rtol=1.e-4,atol=1.e-6)


def test_tile_seam_wraps_and_follows_world_space():
    y,x=np.mgrid[:32,:32].astype('f')
    source=np.stack([np.cos(x*np.pi/16),np.sin(y*np.pi/16)],axis=2)
    points=np.array([[.1,-.98],[.3,.22],[.31,.22],[.3001,.22]],'f')
    np.testing.assert_allclose(m.wrap(source,points+1.),m.wrap(source,points),atol=.00001)
    assert m.wrap(source,points)[1,0]<0.


def test_external_pores_stop_at_lip_and_mucosa_and_are_deterministic():
    t=np.random.default_rng(318).standard_normal((128,128,3)).astype('f')
    p=np.array([[29.,0.,97.],[29.,0.,97.],[29.,0.,97.],[29.,0.,97.]],'f')
    lip=np.array([0.,1.,0.,0.],'f')
    e=np.array([True,True,False,True])
    f=m.pattern(p,lip,e,t,m.OPT)
    assert np.isfinite(f).all() and f.ndim==2
    assert f[0,0]!=0. and f[1,0]==f[2,0]==0.
    np.testing.assert_allclose(f[0],f[-1])
    np.testing.assert_allclose(f[0:2],m.pattern(p[:2],lip[:2],e[:2],t,m.OPT),atol=1.e-6)


def test_bad_tile_stops_before_decode(tmp_path):
    path=tmp_path/'skin.zip'
    path.write_bytes(b'something else')
    with pytest.raises(ValueError,match='checksum'):
        m.decode(path,'bad')


def test_world_space_normal_uses_correct_pixel_metric_and_tangent_handedness():
    y,x=np.mgrid[:205,:218].astype('f')
    p=np.stack([.10*x+.03*y,-.06*y,y*0.],axis=2)
    h=.08*p[:,:,0]-.11*p[:,:,1]
    n=m.tangent_normals(p,h,np.ones(h.shape,bool))
    expected=np.array([-.08,.11,1.])
    expected/=np.linalg.norm(expected)
    np.testing.assert_allclose(n[34:103,47:106].mean(axis=(0,1)),expected,atol=5.e-5)
    # A discontinuous UV join must not create a false spike in the new normals.
    p[:,90:,0]+=90
    h[:,90:]+=.28
    n=m.tangent_normals(p,h,np.ones(h.shape,bool))
    assert np.max(abs(n[:,89:91,:2]))<.14
    np.testing.assert_allclose((n**2).sum(2),1.,atol=1.e-6)


def test_address_overdrawn_band_only_for_excess_control_energy():
    assert m.tone_strength(np.array([.02,.02,.014,.012]),np.array([.019,.018,.014,.014]),True)==0.
    assert .08<m.tone_strength(np.array([.02,.02,.014,.012]),np.array([.02,.024,.014,.014]),True)<.31
    assert m.tone_strength(np.array([.02,.02,.014,.012]),np.array([.02,.024,.014,.014]),False)==0.
