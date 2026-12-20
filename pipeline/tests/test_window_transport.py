"""Numerical contracts for the natural-light screen. No Blender or photo access in tests."""
import numpy as np
import pytest
from scripts import window_transport as t


def test_uniform_dome_preserves_energy_and_diffuse_level():
    light=np.ones((180,360,3))*np.array([.2,1.4,.04])
    grid=t.radiance(light,45,90)
    assert grid.shape==(45,90,3) and np.allclose(grid,light[0,0],atol=1.e-6)
    dirs=t.directions(45,90)
    np.testing.assert_allclose(np.linalg.norm(dirs,axis=1),1.,atol=1e-6)
    n=np.array([[0.,1.,0.],[1.,0.,0.],[0.,0.,1.],[0.,-.6,.8]])
    trans=(n@dirs.T).clip(min=0.)*4./len(dirs)
    rows=t.rotate(grid)
    assert rows.shape==(len(dirs),90,3)
    np.testing.assert_allclose(trans@rows[:,:,1],1.4,atol=.002)


def test_pixel_area_and_yaw_follow_blender_u_coordinate():
    light=np.zeros((45,90,3))
    light[19,11,1]=8.
    grid=t.radiance(light,19,30)
    solid=np.cos(np.arange(46)*np.pi/45)
    assert grid.sum()/grid.shape[0]/grid.shape[1]==pytest.approx(8.*(solid[19]-solid[20])/180.,rel=1.e-6)
    dirs=t.directions(19,30)
    from scripts.room import latlong
    for i in [0,1,11,26]:
        row=t.rotate(grid)[:,i,1]
        uv=latlong(dirs,i*2*np.pi/30)[row.argmax()]
        assert abs(uv[0]-11.5/90)<1./30 and abs(uv[1]-19.5/45)<.05
    with pytest.raises(ValueError):
        t.radiance(light,21,32)


def test_spherical_transfer_handles_baffles_and_uniform_albedo():
    rays=t.directions(32,64)
    n=np.repeat([[0.,0.,1.]],4,axis=0)
    sight=n.copy()
    visible=np.ones((len(n),len(rays)),bool)
    visible[1,rays[:,0]>0]=False
    visible[2]=False
    d,s=t.transfer(rays,n,sight,visible,.53)
    total=d.sum(axis=1)
    assert np.isclose(total[0],1.,rtol=.001)
    assert np.isclose(total[1],.5,rtol=.001)
    assert total[2]==0. and not s[2].any()
    assert s[0].sum()>0 and np.isfinite(s).all()
    with pytest.raises(ValueError):
        t.transfer(rays,n,sight,visible[:,:-1],.53)


def test_fitting_cannot_read_designated_reserve_samples():
    rng=np.random.default_rng(211)
    signal=rng.uniform(.04,.37,(240,3))
    fit=np.arange(240)%3!=0
    scene=np.stack([signal,signal*rng.uniform(.52,1.34,(240,1))],axis=1)
    data=signal*1.65
    a=t.calibrate(scene,data,fit)
    data[~fit]=.04
    b=t.calibrate(scene,data,fit)
    assert np.isclose(a[0]['gain'],1.65,rtol=.0001)
    assert a[0]['fit']<a[1]['fit'] and a[0]['held']<1e-5
    assert a[0]['fit']==b[0]['fit'] and a[0]['gain']==b[0]['gain'] and b[0]['held']>.1
    with pytest.raises(ValueError):
        t.calibrate(scene,data,np.ones_like(fit))


def test_orientation_screen_only_looks_at_training_and_checks_wrap():
    sample=[dict(yaw=np.deg2rad(k),fit=f,held=f) for k,f in [(174,.12),(-178,.09),(108,.17),(38,.2)]]
    picked=t.shortlist(sample,2,31.)
    assert [x['fit'] for x in picked]==[.09,.17]
    sample[-1]['held']=0.
    assert t.shortlist(sample,2,31.)==picked
    with pytest.raises(ValueError):
        t.shortlist(sample,4,31.)


def test_analytical_radiance_is_relative_to_diffuse_color_and_adds_achromatic_specular():
    unit=t.directions(16,32)
    n=np.repeat([[0.,0.,1.]],3,axis=0)
    vis=np.ones((len(n),len(unit)),bool)
    base=np.array([[.12,.2,.1],[.3,.1,.45],[.25,.12,.9]])
    lights=t.rotate(np.ones((16,32,3)))
    result=t.integrate(unit,n,n,vis,base,lights,2)
    assert result.shape==(3,32,3)
    np.testing.assert_allclose(result[:,0]-base,result[:,-1]-base,atol=1e-5)
    shift=(result[:,0]-base).ravel()
    assert shift.min()>.001 and shift.max()-shift.min()<1.e-5
