"""Fit side coverage with the photographed projection, displacement and diameter held accountable."""
import numpy as np
import pytest
from scripts import temporal_transport as t


def strands():
    rng=np.random.default_rng(41)
    p=rng.normal([68.,62.,38.],[2.,7.,8.],size=(66,1,3))
    p=p+rng.normal([.74,-.45,-.28],[.24,.19,.14],size=p.shape)*np.linspace(0,1,5)[None,:,None]
    r=np.broadcast_to(np.linspace(.029,.015,5)[None,:],p.shape[:2]).copy()
    return p,r


def test_directional_coverage_gradient_matches_finite_differences():
    p,r=strands()
    rng=np.random.default_rng(17)
    xy=np.column_stack([p[:,0,2]-8.,p[:,0,1]-30.])
    basis=t.frame(np.array([.66,0.,.751]),len(p))
    model=t.channel(p,r,basis,xy,[60,65],[2.2,1.45])
    desired=model['initial']*.92
    par=rng.normal(0.,.035,(len(p),4))
    v=rng.normal(0.,.025,par.shape)
    val,grad=t.objective(par,[(model,desired,1.6)],.019)
    def evaluate(x):
        return t.objective(x,[(model,desired,1.6)],.019)[0]
    eps=.00001
    assert val>0 and np.isclose(np.sum(grad*v),(evaluate(par+eps*v)-evaluate(par-eps*v))/(2*eps),rtol=1e-5)
    with pytest.raises(ValueError):
        t.frame(np.array([0.,0.,0.]),len(p))


def test_volume_transport_is_bounded_preserves_the_follicle_and_taper():
    p,r=strands()
    action=np.random.default_rng(377).normal(0.,.32,(len(r),4))
    q,rad=t.edit(p,r,action,[.65,1.,.86,1.])
    assert np.array_equal(p[:,0],q[:,0]) and np.all(rad>0)
    assert np.max(np.linalg.norm(q-p,axis=2))<=t.OPT['max_shift_mm']+.000001
    assert np.allclose(rad/r,(rad/r)[:,[0]])
    a,b=t.edit(p,r,action,[0.,0.,0.,0.])
    assert np.array_equal(p,a) and np.array_equal(r,b)
    with pytest.raises(ValueError):
        t.edit(p,r,action,[2.,np.nan,.42,.33])


def test_guide_is_conservative_and_suppresses_an_island_at_the_front():
    x=np.arange(68)
    row=.18-.0019*x+.10*np.exp(-.5*((x-47)/4.)**2)
    field=np.tile(row,(54,1))
    guided=t.goal(field)
    assert np.max(np.diff(guided[:,21:59],axis=1))<.00001
    assert guided[29,46]<field[29,46] and guided[29,34]>field[29,34]
    assert np.all(guided>=0.) and abs(guided.sum()/field.sum()-1.)<.031


def test_choose_uses_only_fit_and_projected_prior_for_ranking():
    rows=[dict(fit=.2,held=.2),dict(fit=.197,held=.201),dict(fit=.199,held=.184)]
    assert t.rank(rows,[.11,.054,.056])==1
    rows[1]['held']=.57
    assert t.rank(rows,[.11,.054,.056])==1
    rows[1]['fit']=.211
    assert t.rank(rows,[.11,.054,.056])==2
    assert t.rank(rows,[.11,.098,.112])==0


def test_angular_recheck_requires_real_cycles_falloff_on_both_cameras():
    def exposure(a,b):
        return [dict(shadow=a),dict(shadow=b)]
    assert t.angular_pass([exposure(.04,.026),exposure(.017,.015)])
    assert not t.angular_pass([exposure(.04,.012),exposure(.017,.024)])
    assert not t.angular_pass([exposure(.04,.04),exposure(.017,.017)])
    with pytest.raises(ValueError):
        t.angular_pass([exposure(.04,.013)])
