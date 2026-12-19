import numpy as np
import pytest
from scripts import brow_albedo as b


def test_protected_brow_area_controls_brightening_and_keeps_tangent_hairs():
    prior=np.array([.015,.0,.009,.02,.016])
    target=np.array([.5,.02,.36,.015,.016])
    area=np.array([1.,1.,4.,1.,2.])
    q=b.coat(prior,target,area,[.02,.55,.48,.014,.425])
    assert np.all(q>=0) and max(q)<.425
    assert q[0]>q[2]>.019 and q[4]==prior[4]
    assert q[3]<prior[3]
    assert np.average(q-prior,weights=area)<=.01400001
    with pytest.raises(ValueError):
        b.coat(prior,target,area*-1,[.02,.55,.48,.014,.425])


def test_radiance_score_ignores_reserved_pixels_and_penalizes_loss_of_bright_lines():
    r,c=np.mgrid[:81,:59]
    train=(r+c*2)%6<4
    target=np.ones_like(r,dtype='f')*.47
    target[c%8==3]+=.14
    src=target.copy()
    src[:]=.47
    w=np.ones_like(target)
    a=b.measure(target,src,w,train,1.)
    assert a['power']>.01 and a['bright']>.006 and a['cost']>.01
    src[~train]=1.
    assert b.measure(target,src,w,train,1.)==a
    assert b.measure(target,target,w,train,1.)['cost']<1.e-7


def test_darkening_unsupported_hairs_does_not_qualify_only_on_training_error():
    base=dict(cost=.111,bright=.04,bias=.011,local=.09,line=.047,low=.054,raw=.07,power=.03)
    trial=dict(base,cost=.104,bright=.038,bias=.01,line=.044)
    a=dict(fit=base,held=base)
    z=dict(fit=trial,held=trial)
    assert b.qualified(a,z)
    assert not b.qualified(a,dict(fit=trial,held=base))
    assert not b.qualified(a,dict(fit=trial,held=dict(trial,low=.068)))


def test_search_rejects_excessive_power_error_on_fit_without_peeking_at_test():
    base=dict(cost=.111,bright=.04,bias=.011,local=.09,line=.047,low=.054,raw=.07,power=.03)
    x=dict(base,cost=.103,power=.051)
    y=dict(base,cost=.106,power=.03)
    assert b.choice([base,x,y])==2
    assert b.choice([base,x])==0
    assert b.choice([base,dict(base,cost=.112)])==0
