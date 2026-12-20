import numpy as np
import pytest
from scripts import temple_sensor as s


def test_each_curve_uses_its_integrated_diameter_at_the_sensor():
    pixels=np.array([[[1.5,1.5],[6.5,1.5],[6.5,4.5]],[[2.,3.],[2.,2.],[2.,1.]]])
    width=np.array([[.4,.3,.2],[.2,.2,.2]])
    a=s.contributions(pixels,width,(8,9),6)
    assert a.shape==(72,2)
    assert np.allclose(a.sum(axis=0),[[.35*5+.25*3,.4]])
    assert np.all(a.data>=0.)
    assert np.count_nonzero((a@np.array([0.,1.])).reshape(8,9))==3
    with pytest.raises(ValueError):
        s.contributions(pixels,-width,(8,9),6)


def test_bounds_without_validation_leakage():
    from scipy.sparse import csr_matrix
    rng=np.random.default_rng(995)
    mask=rng.uniform(.3,1.,(20,20))
    table=csr_matrix(rng.uniform(0.,.29,(400,32)))
    target=rng.uniform(.18,.38,(20,20))
    base=target+.034
    fit=rng.random(target.shape)>.3
    section=dict(photo=target.copy(),w=mask,test=~fit)
    prior=np.r_[np.zeros(7),np.linspace(-.075,.19,25)]
    freedom=np.r_[np.zeros(7),np.linspace(.28,.08,25)]
    def solve():
        return s.balance(table,section,base,prior,freedom,.002)
    x=solve()
    assert np.max(np.abs(x-prior)-freedom)<1.e-6
    assert abs(x[:7]).max()==0. and np.linalg.norm(x-prior)>.012
    assert np.mean((table@x).reshape(target.shape)[fit])>0.
    section['photo'][~fit]=0.
    assert np.allclose(x,solve(),rtol=0,atol=1e-8)
    section['w']*=0
    with pytest.raises(ValueError):
        solve()


def test_remap_local_modes_without_modifying_legacy_modes():
    assert s.h.which({},'spread')==3
    assert s.h.which({'labels':['original','trial']},'trial')==1
    with pytest.raises(ValueError):
        s.h.which({'labels':['trial','original']},'trial')
    with pytest.raises(ValueError):
        s.h.which({'labels':['original','trial','trial']},'trial')


def test_restores_clipped_profile_after_perspective_compensation():
    r=np.array([[.05850,.058507,.05851,.053,.044],[.017,.012,.008,.006,.005]],'f')
    out=s.clip_taper(r,np.array([[1.02]*5,[1.]*5]))
    assert np.all(np.diff(out,axis=1)<=0.)
    assert out[0].max()<=np.float32(.0585)
    assert np.array_equal(out[1],r[1])
    with pytest.raises(ValueError):
        s.clip_taper(r,-np.ones_like(r))


def test_cost_measures_short_margin_and_long_discontinuity_together():
    x=np.arange(-46.5,3.,3.).tolist()
    calm=dict(contrast=dict(centres=x,profile=[3.]*len(x)),reverse=0.)
    patch=dict(contrast=dict(centres=x,profile=[4. if -6.<u<0. else 3. for u in x]),reverse=1.)
    filled=dict(patch,reverse=.1)
    assert s.cost(calm)==0. and s.cost(patch)>s.cost(filled)>0.
    assert s.cost(filled)>.46
    with pytest.raises(ValueError):
        s.cost(dict(calm,contrast=dict(centres=x[:2],profile=[3.,4.])))


def test_blender_archive_contains_each_comb_and_its_actual_settings():
    a=s.registration(s.OPT['modes'])
    assert a['labels']==['original',*s.OPT['modes']]
    assert a['options']['options'][0]==['original',0.,0.,0.,0.,0.]
    for i,k in enumerate(a['labels'][1:],start=1):
        assert a['options']['options'][i]==s.OPT['modes'][k]
