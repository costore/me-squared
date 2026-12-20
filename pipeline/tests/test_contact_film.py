import numpy as np
import pytest
from scripts import contact_film as cf


def test_lobe_in_middle_is_not_hidden_by_narrow_edge_test():
    x=np.linspace(-32,32,65)
    contacts=np.c_[np.full((80,),60.),np.arange(25.,105.)]
    def response(u):
        a=np.zeros((136,120,3),'f')+42.
        a[:,28:93]+=u[None,:,None]
        return cf.profile(a,contacts,[0,0,120,136],1.,'R')
    before=response(9*(x>0).astype(float))
    after=response(9./(1.+np.exp(-x/5.)))
    dark=response(9./(1.+np.exp(-x/4.))-15.*np.exp(-((x-9)/4)**2))
    assert cf.evaluate(before,after)['passage']
    assert not cf.evaluate(before,before)['passage']
    assert not cf.evaluate(before,dark)['passage']
    assert dark['trough']>3
    with pytest.raises(ValueError):
        cf.profile(np.zeros((120,30,3),'f'),contacts,[0,0,120,136],1.,'R')


def test_smooth_transition_retains_existing_edge_hue():
    ref=dict(peak=2.5,bend=1.3,trough=.8,rise=3.,slope_rms=1.5,span=16.)
    good=dict(peak=.66,bend=.36,trough=1.2,rise=1.5,slope_rms=1.,span=14.)
    assert cf.evaluate(ref,good)['passage']
    for key,val in [('trough',7.),('peak',2.8),('span',3.),('bend',2.8)]:
        assert not cf.evaluate(ref,dict(good,**{key:val}))['passage']
