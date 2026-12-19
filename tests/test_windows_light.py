import numpy as np
import pytest
from scripts.window_fit import axes, project, visible, linear_fit, compare


def test_panel_coordinates_and_twist():
    point=np.array([0.,-.891,.034])
    center=np.array([0.,-.091,.034])
    u,v=axes(point,0.)
    np.testing.assert_allclose(u,[1,0,0])
    np.testing.assert_allclose(v,[0,0,1.])
    pos=point+.06*u+.013*v
    opts=dict(location=point,size=[.18,.12],panes=[1,1],mullion=.09,tilt=0.)
    origins=np.tile(center,(2,1))
    rays=np.stack([pos-center,center-pos])
    uv=project(origins,rays,opts)
    np.testing.assert_allclose(uv[0],[.06,.013])
    assert not np.isfinite(uv[1]).all()
    assert visible(uv,opts).tolist()==[True,False]
    rolled=project(origins,rays,dict(opts,tilt=np.pi/2.))
    np.testing.assert_allclose(rolled[0],[.013,-.06])


def test_window_crossbars_and_empty_space_reject_rays():
    s=dict(size=[1.,1.],panes=[2,3],mullion=.07)
    uv=np.array([[-.20,.0],[.0,.0],[.25,.5/3.],[.164,.49],[.501,.013]])
    np.testing.assert_equal(visible(uv,s),[True,False,False,False,False])


def test_spectral_solve_rejects_negative_power_and_prevents_leakage():
    rng=np.random.default_rng(961)
    x=rng.uniform(size=(500,3,4)).astype('f')*.023
    ref=np.ones((500,3),'f')*.031
    k=np.array([[1.,.53,.31],[1.,1.,1.],[.72,.6,.3],[.04,.06,.03]])
    goal=ref+np.einsum('ijk,kj->ij',x,k)
    w=np.ones(500)
    w[::5]=0.
    goal[::5]=.99
    result=linear_fit(ref,x,goal,w,ridge=.00000001,limit=2.)
    np.testing.assert_allclose(result,k,atol=.002)
    negative=linear_fit(ref,x,ref*.04,w,ridge=.00000001,limit=2.)
    assert np.max(abs(negative))<1.e-6


def test_paired_metric_responds_to_glint_displacement_and_chroma():
    a=np.ones((111,280,3),'f')*.172
    a[34:64,123:128]=[.24,.71,.45]
    w=np.ones_like(a[:,:,0])
    w[:2]=0.
    assert compare(a,a,w,1.)['loss']<1.e-6
    assert compare(a,a[:,:,[1,2,0]],w,1.)['loss']>.001
    assert compare(a,np.roll(a,8,1),w,1.)['loss']>.002
    with pytest.raises(ValueError):
        compare(a,a,w*0.,1.)
