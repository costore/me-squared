"""The dimming estimate must arise from the two studio groups alone."""
import numpy as np
import pytest
from scripts import studio_flux as s
from scripts.portrait_meter import nodes


def test_fit_uses_signed_response_and_is_robust_to_a_bright_frame_edge():
    rng=np.random.default_rng(3214)
    t=nodes(17)
    lut=np.stack(np.meshgrid(t,t,t,indexing='ij'),axis=-1)
    a=rng.uniform(.04,.17,(1200,3))
    b=rng.uniform(.01,.12,(1200,3))
    whole=.18+a+b
    goal=np.array([.117,.08])
    delta=(a*goal[0]+b*goal[1])@np.array([.2126,.7152,.0722])*255
    delta[0:6]=38
    q=s.fit(whole,a,b,delta,lut)
    assert np.allclose(q['gains'],1./(1-goal),atol=.003)
    with pytest.raises(ValueError):
        s.fit(whole,a,a,delta,lut)


def test_approval_preserves_every_unrelated_lamp_selector():
    scene=dict(power={'A':[.5,[1.,1.,1.],[2.,1.,0.]],'B':[1.,[.5,.5,.5],[0.,1.,1.]]},count=35)
    value=dict(scene,power=dict(scene['power'],A=[.55,*scene['power']['A'][1:]]))
    assert s.unchanged(scene,value,{'A':1.1})
    assert not s.unchanged(scene,value,{'A':1.2})
    assert not s.unchanged(scene,dict(value,count=34),{'A':1.1})
    assert not s.unchanged(scene,dict(value,power={'A':value['power']['A']}),{'A':1.1})
