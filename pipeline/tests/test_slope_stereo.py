import numpy as np
import pytest
from scripts.slope_stereo import directions, differential, gradient_map, path_quality, source_band


def test_odd_bands_separate_three_axes_from_quadratic_sensor_response():
    d=directions(.065)
    assert d.shape==(8,3)
    a=np.array([[.3,.02,-.17],[.04,.62,.03],[-.11,-.05,.45]])
    observations=np.stack([np.ones((2,2,3))*.31+v@a+np.square(v[0]-v[1]) for v in d])
    base,J=differential(d,observations)
    assert np.allclose(J[1,1],a.T,atol=.0001)
    assert np.allclose(base[0,0],.31+.065**2*2)
    with pytest.raises(ValueError):
        differential(d[:-1],observations)


def test_image_depth_projection_gradients_reproduce_an_inclined_plane():
    # Coordinates of a central ray, one millimetre per five pixels.
    h,w=7,9
    J=np.zeros((h,w,3,3))
    J[:,:,:,0]=.31
    J[:,:,:,1]=.24
    J[:,:,:,2]=.03
    K=gradient_map(J,1700,np.full((h,w),340.),(w,h))
    assert np.allclose(K[h//2,w//2,:,0],-1.55)
    assert np.allclose(K[h//2,w//2,:,1],-1.20)
    assert K[3,6,0,0]>K[3,3,0,0]


def test_depth_shading_prediction_is_checked_by_magnitude_and_alignment():
    y,x=np.mgrid[:24,:24]
    z=(np.sin(x/3.+y/1.81)*.012).astype('f')
    w=np.ones_like(z)
    assert path_quality(z,z,w)['valid']
    assert not path_quality(z,-z,w)['valid']
    assert not path_quality(z*.17,z,w)['valid']


def test_saturated_and_withheld_sites_do_not_supply_detail():
    base=np.ones((86,92,3),'f')*.52
    source=base.copy()
    source[34:52,35:50,:]=.87
    mask=np.ones(base.shape[:2],'f')
    mask[31:59,30:51]=0.
    band=source_band(source,base,mask,1.,(.72,4.36))
    assert abs(band).max()<.0001
    source[26:28,21:24]=.63
    band=source_band(source,base,mask,1.,(.72,4.36))
    assert band[26:28,21:24].mean()>.022


def test_recover_integrable_offsets_from_orthogonal_and_diagonal_tilt():
    from scripts.slope_stereo import inverse, stencil, OPT
    y,x=np.mgrid[:48,:64]
    influence=np.ones((48,64),'f')
    influence[[0,-1]]=0.
    influence[:,[0,-1]]=0.
    z=.009*np.sin(.51*x)*np.cos(.43*y)*influence
    k=np.stack([np.ones_like(z)*1.3,np.sin(x*.24)*.7],axis=-1)
    observed=stencil(z,k)
    h,stats=inverse(k,observed,influence,dict(OPT,ridge=.019,bend=.002,membrane=.001,irls=2))
    assert stats['rms_after']<.2*stats['rms_before']
    assert np.corrcoef(h.ravel(),z.ravel())[0,1]>.86
    assert np.max(abs(h))<OPT['limit_mm']
    assert not h[0].any()


def test_tilt_does_not_draw_at_the_collector_boundary():
    from scripts.slope_stereo import inverse,OPT
    k=np.array([.84,.37])*np.ones((32,34,2))
    y=np.zeros((32,34))
    y[11:,8:13]=-.047
    mask=np.ones_like(y)
    mask[11:,8:13]=0.
    z,stats=inverse(k,y,mask,OPT)
    assert abs(z).max()==0.


def test_depth_to_registered_uv_respects_texel_order_and_subframe_pixels():
    from scripts.slope_stereo import transfer
    y,x=np.mgrid[:14,:19].astype('f')
    h=.821*x+1.913*y
    sites=np.array([[6,5],[8,7],[9,4]])
    ids=np.array([4,9,17],dtype='i')
    z=transfer(h,sites,ids,np.array([1.,.9,.0]),(5,5),(14,19))
    assert z.shape==(5,5)
    assert np.isclose(z.ravel()[4],h[5,6])
    assert abs(z.ravel()[9]-.9*h[7,8])<.0001 and z.ravel()[17]==0.
    assert np.count_nonzero(z)==2
    with pytest.raises(ValueError):
        transfer(h,sites,np.array([4,4,9]),np.ones(3),(6,6),(14,19))
