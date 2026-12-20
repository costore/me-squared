import numpy as np
import pytest
from scripts import palpebral as pp


def test_registered_ids_match_the_footprint_and_separate_tissues():
    a=np.zeros((63,91,3),'f')
    a[:,2:22,0]=1.
    a[:,22:51,1]=1.
    a[:,51:58,2]=1.
    b=a.copy()
    b[:,2:22,0]=.93
    b[:,51:58,2]=0.
    b[:,51:58,1]=1.
    parts=pp.support(a,b)
    assert np.mean(parts['film'])==pytest.approx(7/91)
    assert np.mean(parts['skin'])==pytest.approx(20/91)
    assert np.mean(parts['globe'])==pytest.approx(29/91)
    assert not parts['lash'].any()
    b[:,3:12]=0.
    assert np.mean(pp.support(a,b)['lash'])==pytest.approx(9/91)
    with pytest.raises(ValueError):
        pp.support(a,b[1:])


def test_photometric_contours_do_not_regress_on_either_lid():
    a=dict(held=1.,fit=1.,R=1.,L=1.,excess=1.,inner=1.,edge=1.)
    b=dict(a,held=.89,fit=.94,R=.94,L=.93,excess=.83,edge=.92)
    assert pp.improves(a,b)
    for name in a:
        assert not pp.improves(a,dict(b,**{name:1.17}))


def test_sparse_lid_basis_conserves_weight_and_decouples_sides():
    t=np.linspace(0.,1.,141)
    side=(np.arange(141)%2).astype(int)
    a=pp.ridge(t,np.full_like(t,.82),side)
    b=pp.ridge(t,np.full_like(t,2.59),side)
    assert a[68:74].min()>.8 and b.max()<.016 and max(a)<=1.
    assert a[0]==a[-1]==0.
    W=pp.basis(t,side)
    assert W.shape==(len(t),2*pp.OPT['curve']['knots'])
    np.testing.assert_allclose(W.sum(1),1.,rtol=.00001)
    k=W.shape[1]//2
    assert not W[side==0,k:].any() and not W[side==1,:k].any()
    with pytest.raises(ValueError):
        pp.basis(t,side*3)


def test_lid_solver_alters_only_observed_sites_and_does_not_learn_held_out_samples():
    rng=np.random.default_rng(84)
    u=rng.random(1024)
    side=rng.integers(0,2,len(u))
    W=pp.basis(u,side)
    J=rng.normal(0.,.031,(len(u),3,4))
    w=np.ones(len(u))
    w[::3]=0.
    err=J[:,:,1]*np.sin(np.pi*u[:,None])*.57
    theta=pp.solve(J,W,err,w)
    resid=err-np.einsum('ncs,ns->nc',J,W@theta)
    assert np.linalg.norm(resid[w>0])<.36*np.linalg.norm(err[w>0])
    err[::3]=1.
    np.testing.assert_allclose(pp.solve(J,W,err,w),theta,atol=1.e-9)
    assert np.max(abs(theta))<=1.00001


def test_wet_material_response_is_finite_and_preserves_zero_gain_exactly():
    rgb=np.asarray([[.87,.40,.51],[.67,.31,.29]],'f')
    flags=np.array([1.,0.])
    step=np.ones((2,4))
    gain=pp.apply('albedo',rgb,flags,step)
    assert np.all(gain[0]<rgb[0])
    np.testing.assert_array_equal(gain[1],rgb[1])
    sub=pp.apply('subsurface',np.float32([.32,.28]),flags,step)
    assert 0.<sub[0]<.32 and sub[1]==np.float32(.28)
    with pytest.raises(ValueError):
        pp.apply('normal',rgb,flags,step)


def test_atlas_pose_uses_true_arclength_and_distance_on_each_lower_rim():
    x=np.linspace(0.,1.,90)**1.71
    arcs=[np.c_[s*(39.-x*23.),np.full_like(x,32.),np.full_like(x,87.)] for s in [-1,1]]
    pts=np.array([[-27.5,31.6,87.3],[26.,32.,86.],[30.,28.,85.]])
    t,d,side=pp.coordinates(pts,arcs)
    np.testing.assert_allclose(t,[.5,13/23,9/23],atol=.012)
    np.testing.assert_allclose(d,[.5,1.,np.sqrt(20)],atol=.035)
    np.testing.assert_array_equal(side,[0,1,1])


def test_field_choice_cannot_use_holdout():
    a=[dict(fit=1.,held=1.),dict(fit=.71,held=.99),dict(fit=.75,held=.54)]
    assert pp.pick(a)==1
    a[1]['held']=2.4
    assert pp.pick(a)==1
    with pytest.raises(ValueError):
        pp.pick([a[0]])


def test_read_texture_supports_grayscale_scalar_and_full_colour_16_bit(tmp_path):
    import cv2 as cv
    v=np.arange(42,dtype='u2').reshape(6,7)
    for a in (v,np.dstack([v,v*20,v*513])):
        path=tmp_path/'map.png'
        assert cv.imwrite(str(path),a)
        result=pp.map_data(path)
        source=a[:,:,::-1] if a.ndim==3 else a
        np.testing.assert_allclose(result,source/65535.,rtol=1e-6)
