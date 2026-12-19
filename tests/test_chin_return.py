import numpy as np
import pytest
from scripts import chin_return as c


def test_only_pale_shaft_contributions_are_damped():
    n=7
    r=np.full((n,7),.027)
    base=np.full(n,.04)
    raised=base+np.array([.8,.8,.8,.8,.8,.8,0.])
    width=r*(1+.5*(raised-base))[:,None]
    before=width.copy()
    chin=np.array([1.,1.,1.,0.,0.,0.,1.])
    excess=np.array([1.,.5,0.,1.,.5,0.,1.])
    new,tones=c.dampen(r,base,width,raised,chin,excess,[.92,.28,.35,.03])
    assert base[0]<tones[0]<tones[1]<tones[2]<tones[3]<tones[4]<tones[5]
    assert tones[6]==base[6] and np.all(new<=before) and np.all(new>=r)
    np.testing.assert_array_equal(width,before)
    with pytest.raises(ValueError):
        c.dampen(r,base,width,raised,chin,excess,[.27,1.3,0.,0.])


def test_retention_cost_is_independent_of_held_tails_and_prefers_broad_support():
    def sample(loss,peak,hot=False):
        t=dict(score=loss,loss=loss,overshot=hot,shade=.03,texture=.05,detail=.07,
               segments={k:dict(target=dict(bright=.002),rendered=dict(bright=peak)) for k in ['wing_R','wing_L','chin']})
        return dict(fit=t,held=t.copy())
    series=[sample(.176,0.),sample(.167,.0021),sample(.166,.00281),sample(.169,.001)]
    assert c.choose(series)==1 and c.valid(series[0],series[1])
    series[1]['held']['overshot']=True
    assert c.choose(series)==1 and not c.valid(series[0],series[1])
