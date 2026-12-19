import numpy as np
import pytest
from scripts import direct_balance as db


def test_lamp_ratios_do_not_double_count_a_fixed_reflection_or_divide_by_black():
    combined=np.array([[.55,.1,.2],[0.,0.,0.]])
    base=np.array([[.66,.1,.2],[.13,.14,.2]])
    groups=np.stack([combined*.16,combined*.46],-1)
    factors=db.attenuation(base,combined,groups)
    assert factors.shape==(2,3,2) and np.isfinite(factors).all()
    np.testing.assert_allclose(factors[1],0.)
    assert np.all(factors[0].sum(-1)<base[0]) and factors[0,0,0]>groups[0,0,0]


def test_spectral_light_solution_has_analytic_derivative_and_reduces_real_residual():
    from scripts.irradiance import display
    rng=np.random.default_rng(78)
    n=176
    field=rng.uniform(.008,.115,(n,3,3))
    fixed=rng.uniform(.002,.071,(n,3))
    perturb=np.array([[.55,.58,.60],[1.46,1.39,1.41],[.91,.87,.88]])
    target=display(fixed+np.einsum('nci,ic->nc',field,perturb),.646,.14)[0]
    cfg=dict(gamma=.645,exposure=.14)
    base=fixed+field.sum(-1)
    blob=dict(start=base,field=field,target=target,importance=np.ones(n)/n,
              count=n,penalty=np.ones(3),profile=[],camera=cfg)
    eval_,x,bounds=db.objective(blob,.0)
    x=x+rng.normal(0.,.031,len(x))
    value,g=eval_(x)
    dx=rng.normal(size=len(x))
    eps=1.e-6
    sec=(eval_(x+eps*dx)[0]-eval_(x-eps*dx)[0])/(2.*eps)
    assert np.isclose(sec,g@dx,rtol=.0001,atol=1.e-6)
    result=db.solve(blob,.0)
    assert result['final']<result['initial']*.13
    gains=np.array(result['gain'])
    assert gains[0].mean()<.81 and gains[1].mean()>1.27 and np.all(gains>0)


def test_replay_reencodes_colour_gains_and_preserves_angular_geometry():
    bank=[dict(position=[.5,.3,.8],energy=.466,color=[.98,.91,1.],spread=.082),
          dict(position=None,energy=.52,color=[.7,1.,.92])]
    x=np.array([[1.05,1.2,.96],[.91,.89,.83]])
    lights=db.recover(bank,x)
    for i,item in enumerate(bank):
        w=lights[i]
        assert w['position']==item['position'] and w.get('spread')==item.get('spread')
        assert max(w['color'])<=1. and min(w['color'])>0.
        np.testing.assert_allclose(np.array(w['color'])*w['energy'],np.array(item['color'])*x[i]*item['energy'])
    assert bank[0]['energy']==.466
    with pytest.raises(ValueError):
        db.recover(bank,-x)


def test_targets_held_in_entire_strips_and_checkerboard_blocks_have_zero_training_weight():
    a=np.zeros((28,54),bool)
    a[7:21,17:27]=True
    fit,valid=db.holdout(a.shape,13,low=3,guard=a)
    assert (fit&valid).sum()==0 and not np.any(fit[a])
    assert valid.any() and fit.any()


def test_doses_are_ranked_only_on_training_energy_and_regularized():
    from scripts.revision import edits
    base=dict(weighted=5.,shadow=15.)
    small=dict(fit=dict(weighted=4.7,shadow=14.),choice=True,controls=dict(gain=[[.9,.9,.9]]))
    wild=dict(fit=dict(weighted=4.67,shadow=14.),choice=True,controls=dict(gain=[[1.8,1.8,1.8]]))
    broken=dict(wild,choice=False)
    packet=[dict(choices=[broken,wild,small])]
    assert db.preferred(base,packet)==small
    wild['held']=dict(weighted=2.,shadow=6.)
    assert db.preferred(base,packet)==small
    assert db.preferred(base,[dict(choices=[broken])]) is None
    assert edits(dict(native={'balance':{}}))==['balance']


def test_absolute_lamp_application_only_modifies_the_reference_light_powers():
    fixture=[dict(position=[.35,-.22,.8],energy=3.,color=[1.,.7,.8],diameter=.24),
             dict(position=None,color=[.94,1.,1.],energy=.4)]
    changed=db.recover(fixture,np.full((2,3),.76))
    assert db.compatible(fixture,changed)
    changed[0]['diameter']=.14
    assert not db.compatible(fixture,changed)
