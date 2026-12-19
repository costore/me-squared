import numpy as np
from scipy import sparse
import pytest
from scripts import brow_power as bp


def test_slope_interpolates_out_of_band_measurements_without_inverting_sign():
    rng=np.random.default_rng(2512)
    u=rng.uniform(-.06,.06,(17,27))
    v=rng.uniform(-.04,.04,(17,27))
    w=np.ones_like(u)
    w[:4]=0.
    cfg=np.array([[.84,.28],[.36,.14],[0.,.67]])
    basis=np.stack([u,v])
    ref=np.einsum('ab,bhw->ahw',cfg,basis)
    actual=np.einsum('ab,bhw->ahw',cfg,basis*np.asarray([.7,1.4])[:,None,None])
    actual[:,:4]=.95
    result=bp.correction(cfg,basis,actual,w)
    np.testing.assert_allclose(result,[.7,1.4],rtol=.004)
    with pytest.raises(ValueError):
        bp.correction(cfg,basis,actual,w*0.)
    result=bp.correction(cfg,basis,-actual,w)
    assert np.all(result>0.) and np.all(result<.5)


def test_dark_and_pale_strand_power_uses_separate_adjoint_and_respects_holdout():
    rng=np.random.default_rng(874)
    h,w=18,33
    n=12
    base=rng.normal(.42,.085,(h,w))
    ref=base+rng.normal(.01,.061,(h,w))
    J=sparse.random(h*w,n,random_state=rng,density=.38,format='csr')*.06
    J=J@sparse.diags(np.repeat([-1.,1.],n//2))
    weight=rng.uniform(.21,1.,base.shape)
    weight[:,7:16]=0.
    fn=bp.penalty(J,base,ref,weight,1.)
    x=rng.uniform(-.6,.7,n)
    y,g=fn(x)
    for j in range(3):
        u=rng.normal(size=n);step=1.e-6
        diff=(fn(x+step*u)[0]-fn(x-step*u)[0])/(2*step)
        assert np.isclose(g@u,diff,rtol=2.e-6,atol=2.e-6)
    ref[weight==0.]=2.
    val,grad=bp.penalty(J,base,ref,weight,1.)(x)
    np.testing.assert_allclose(grad,g)
    assert val==pytest.approx(y)


def test_spectral_response_excludes_reflection_variants_when_inferring_width():
    from scripts.brow_scatter import OPT
    ids=bp.usable(OPT['profiles'])
    assert ids==[1,8]
    with pytest.raises(ValueError):
        bp.usable([[0,0,0],[1,1,0],[.5,.5,0]])


def test_optical_guard_ignores_other_holdout_outcomes_and_never_lowers_the_previous_bar():
    def val(cost,power,bias=.002):
        row=dict(cost=cost,bright=.01,line=.008,low=.009,raw=.037,bias=bias,power=power)
        return dict(fit=row,held=row.copy())
    candidates=[val(.176,.016),val(.171,.013),val(.169,.019)]
    assert bp.choice(candidates)==1 and bp.guard(candidates[0],candidates[1])
    candidates[1]['held']['power']=.017
    assert bp.choice(candidates)==1 and not bp.guard(candidates[0],candidates[1])
