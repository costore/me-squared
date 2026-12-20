import numpy as np


def test_fractional_factorial_recovers_linear_controls_with_pair_interactions():
    from scripts.spatial_pbr import design,unmix
    code=design()
    assert code.shape==(16,8) and np.all(np.isin(code,[-1.,1.]))
    assert np.allclose(code.T@code,16.*np.eye(8))
    d=np.arange(24).reshape(3,8)*.002
    images=(.47+code@d.T+.014*(code[:,1]*code[:,6])[:,None]).astype('f')
    baseline,slopes=unmix(code,images)
    assert np.allclose(baseline,.47,atol=1.e-6)
    assert np.allclose(slopes,d,atol=1.e-6)


def test_cell_interpolation_reproduces_affine_ramp():
    from scripts.spatial_pbr import lattice
    p=np.random.default_rng(19).random((700,2))*[171.,287.]
    b,shape=lattice(p,(197,300),23.)
    y,x=np.mgrid[:shape[0],:shape[1]]*23.
    f=x-.77*y
    assert b.shape[1]==x.size and np.max(abs(b@f.ravel()-p[:,0]+.77*p[:,1]))<1.e-4
    assert np.all(b.data>=0.) and np.allclose(b.sum(1),1.)


def test_penalty_regularizes_unobserved_areas_and_accepts_local_measurements():
    from scripts.spatial_pbr import lattice,estimate
    rng=np.random.default_rng(31)
    xy=rng.random((5521,2))*[124.,132.]
    b,shape=lattice(xy,(266,147),26.)
    z=rng.normal(0.,.075,(len(xy),8))
    delta=(.56-xy[:,0]*.008)*z[:,0]+.44*z[:,4]
    opt={'clip':.074,'smooth':.00024,'ridge':.00018,'steps':141,'limit':[.87]*8}
    solution,stats=estimate(b,shape,z,delta,np.ones(len(z)),opt)
    actual=b@solution
    assert np.mean(abs(actual[:,4]-.44))<.066
    assert np.mean(abs(actual[:,0]-(.56-xy[:,0]*.008)))<.061
    assert np.max(abs(solution.reshape(*shape,-1)[:,-1,:]))<.04
    assert stats['after']<.29*stats['before']


def test_budgeted_coefficients_are_in_log_units():
    from scripts.spatial_pbr import transfer
    scores=np.ones((155,8))*.37
    visible=np.arange(155)>51
    gains=transfer(scores,visible,[.16,.16,.16,.17,.24,.25,.22,.47])
    assert np.allclose(gains[~visible],1.) and np.allclose(np.log(gains[visible,7]),.37*.47)


def test_stencil_validation_excludes_wrong_nonlinear_response():
    from scripts.spatial_pbr import check_differential
    rng=np.random.default_rng(144)
    dp=rng.normal(.0,.07,(66,88,3))
    test=rng.normal(0.,.007,dp.shape)
    assert check_differential(dp,dp+test,np.ones(dp.shape[:2]))['accepted']
    assert not check_differential(dp,-dp+test,np.ones(dp.shape[:2]))['accepted']


def test_rgb_perturbations_are_not_recovered_when_only_illumination_changes():
    from scripts.spatial_pbr import suppress
    field=np.empty((120,150,8),'f')
    field[:]=np.arange(.23,.31,.0101)
    cast=np.zeros((120,150),'f')
    cast[:,87:]=1.
    protected=suppress(field,cast)
    assert np.allclose(field[:,:77],protected[:,:77])
    assert np.mean(protected[:,88:,:3])<.23*np.mean(field[:,88:,:3])
    assert np.max(abs(protected[:,88:,4:]))<np.max(abs(field[:,88:,4:]))


def test_image_of_constant_coefficients_returns_constant_response():
    from scripts.spatial_pbr import dense
    coeff=np.ones((20,8))*np.arange(8)/12.
    a=dense(coeff,(5,4),(97,80),33)
    assert a.shape==(80,97,8) and np.allclose(a,np.arange(8)/12.)


def test_spatial_training_never_uses_held_colours():
    from scripts.spatial_pbr import statistics
    rng=np.random.default_rng(1)
    target=rng.uniform(.1,.9,(90,90,3)).astype('f')
    base=target*.94
    reaction=rng.normal(0.,.02,(90,90,3,8)).astype('f')
    support=np.ones_like(target[:,:,0])
    support[11:19,44:56]=0.
    revised=target.copy()
    revised[support<.1]=1.
    ids=np.flatnonzero(support.ravel()>.5)[::3]
    a=statistics(base,target,reaction,support,ids,1.)
    b=statistics(base,revised,reaction,support,ids,1.)
    for j in range(3):
        assert np.allclose(a[j],b[j])
    assert a[0].shape[2]==8 and a[0].shape[:2]==a[1].shape==a[2].shape


def test_unsupported_local_sensitivity_keeps_other_physical_maps_intact(tmp_path):
    import pytest
    from scripts.spatial_pbr import trust_map,DifferentialFailure
    m={'skin':np.ones((7,9),'f'),'lip':np.eye(7,9,dtype='f')}
    with pytest.raises(DifferentialFailure):
        trust_map({'skin':{'accepted':False}},m)
    assert np.allclose(trust_map({'skin':{'accepted':False},'lip':{'accepted':True}},m),m['lip'])
