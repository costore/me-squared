import numpy as np
import pytest
from scipy.sparse import csc_matrix
from scripts.brow_tracks import bank,select,lifted_width,response,route


def test_competing_hairs_choose_real_support():
    # Two follicles overlap at the centre, only the first can extend to the missing dark stroke.
    matrix=csc_matrix(np.array([[.85,.12,.09,.07],[.0,.9,.0,.0],[.0,.0,1.,.1],[.0,.0,.0,.92]]))
    target=np.array([.21,.9,1.,0.])
    idx,scale,stats=select(matrix,target,np.ones(4),np.zeros((2,2)),np.full(2,.1),
                           np.full(2,.71),np.full(2,1.29),6,5)
    assert idx.tolist()==[1,0]
    assert np.max(abs(scale-1))<1.e-5
    assert max(np.diff(stats['cost']))<1.e-8
    assert np.isclose(stats['cost'][-1],0.)


def test_zero_weight_is_invisible_and_radius_bound():
    a=csc_matrix(np.eye(4))
    for target in [[0.,4.,5.,0.],[0.,200.,5.,0.]]:
        idx,scale,stats=select(a,np.array(target),np.array([0.,0.,1.,1.]),
               np.zeros((2,2)),np.ones(2)*.1,np.ones(2)*.6,np.ones(2)*1.3,5,5)
        assert idx.tolist()==[0,0]
        np.testing.assert_allclose(scale,[1.,1.3])
    with pytest.raises(ValueError):
        select(a,np.array([0,1,1,0]),np.ones(4),np.zeros((3,2)),np.ones(2),
               np.ones(2)*.5,np.ones(2)*1.5,3,1)


def test_energy_includes_prior_and_matches_explicit():
    rng=np.random.default_rng(1)
    design=rng.normal(size=(190,32))
    design[rng.random(size=design.shape)>.47]=0.
    target=rng.normal(size=190)
    weight=rng.random(size=190)
    pull=rng.random(8)
    cost=rng.random((8,4))
    found,x,data=select(csc_matrix(design),target,weight,cost,pull,np.ones(8)*.7,np.ones(8)*1.38,12,6)
    f=np.arange(8)
    residual=design[:,4*f+found]@x-target
    assert np.isclose(np.sum(weight*residual**2)+np.sum(pull*(x-1.)**2+cost[f,found]),data['cost'][-1])
    assert max(np.diff(data['cost']))<1.e-6


def test_deformed_path_root_and_arc_length():
    x=np.linspace(0.,4.,11)
    p=np.array([[x,x**2*.01,.12*x]]).transpose(0,2,1)
    p=np.concatenate([p,p+[.1,.8,1.]])
    n=np.zeros((2,3))
    n[:,2]=1.
    q,penalty=bank(p,n,16,.18,.24,.29,13)
    assert q.shape==(2,16,11,3)
    np.testing.assert_allclose(q[:,0],p)
    np.testing.assert_allclose(q[:,:,0],np.broadcast_to(p[:,None,0],q[:,:,0].shape))
    assert np.min(penalty[:,1:])>0. and not np.any(penalty[:,0])
    # Root depth and relative distance to the tangent plane stay intact.
    np.testing.assert_allclose(q[:,:,:,2],np.broadcast_to(p[:,None,:,2],q[:,:,:,2].shape))
    length=np.linalg.norm(np.diff(q,axis=2),axis=3).sum(2)
    assert np.all((length/length[:,:1]>.80)&(length/length[:,:1]<1.20))
    assert np.max(abs(q[:,1:]-q[:,:1]))>.22


def test_real_radius_cap_no_thinning_authority_on_untouched():
    r=np.array([[.1,.06],[.04,.01]])
    scaled=lifted_width(r,np.array([1.56,1.46]),.052)
    np.testing.assert_allclose(scaled,[[.1,.06],[.052,.013]])


def test_positive_response():
    from scripts.regions import blur
    density=np.random.default_rng(10).random((57,74)).astype('f')
    tau=.42*density+.16*blur(density,1.02)
    gain,measured=response(density,tau,np.ones_like(tau),1.)
    assert .32<gain<.54 and measured['fit_relative']<.06


def test_bracket_never_uses_held_errors_for_selection():
    rows=[dict(safe=True,index=i,train=dict(loss=v,detail=v,luma_mae=v),held=dict(loss=h))
          for i,(v,h) in enumerate([(1.,1.),(.90,.93),(.95,.55),(.53,.69)])]
    rows[-1]['safe']=False
    assert route(rows)==1


def test_inverse_uses_no_held_reference_pixels():
    from scripts.brow_paths import change,guard
    src=np.random.default_rng(7).random((22,21)).astype('f')
    frame=src*.81
    y,x=np.ogrid[:22,:21]
    train=((x+3*y)%5!=0).astype('f')
    alt=src.copy()
    alt[train==0]=1.
    a=change(frame,src,train,1.,.4,1.2)
    b=change(frame,alt,train,1.,.4,1.2)
    np.testing.assert_allclose(a,b,atol=1.e-6)
    m=lambda e:dict(loss=e,luma_mae=e,detail=e,structure=e,low=e)
    record=lambda x,y:dict(full=m(x),held=m(y))
    assert guard(record(1.,1.),record(.82,.96))
    assert not guard(record(1.,1.),record(.73,1.04))


def test_conserve_coverage_tapers_unseen_fibres_and_equalizes_trial_shadows():
    from scripts.brow_paths import preserve
    lo=np.full(6,.6)
    hi=np.full(6,1.42)
    a=np.array([1.,1.,0.,2.,3.,.4])
    b=np.array([.9,1.13,0.,2.22,3.03,.39])
    x=preserve(a,b,np.array([1.46,1.25,.79,.63,.85,1.33]),lo,hi,.976)
    assert np.isclose(x@b,.976*a.sum())
    assert (x<=hi).all() and (x>=lo).all()
    assert x[2]==1.


def test_coverage_variation_uses_loaded_diameters_and_retains_mass():
    from scripts.brow_paths import varied
    r=np.array([[.01,.007],[.016,.014],[.034,.020],[.041,.032]])
    a=np.ones(4)
    lo=np.full(4,.65)
    hi=np.full(4,1.45)
    beta=varied(a,a,a,lo,hi,.975,r,.68)
    assert beta[-1]>beta[0] and np.isclose(beta.mean(),.975)
    np.testing.assert_allclose(varied(a,a,a,lo,hi,.975,r,0.),.975)
