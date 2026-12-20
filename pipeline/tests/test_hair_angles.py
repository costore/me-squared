import numpy as np
import pytest
from scripts import hair_angles as h


def test_edge_contrast_change_independent_from_brightness_profile():
    x=np.linspace(-48.,5.,650)
    w=np.ones(len(x))
    profile=np.linspace(40,140,len(x))
    constant=np.full(len(x),4.)
    elevated=constant+4.1*np.exp(-.5*((x+3.)/3.8)**2)
    false=h.assess(x,w,profile,elevated)
    real=h.assess(x,w,profile,constant)
    assert false['brightness']==real['brightness']
    assert real['reverse']<.006
    assert false['reverse']>1.3


def test_evidence_gates_and_independent_views():
    global_base=dict(fit=.112,held=.114,coverage=.21,texture=.11,orientation=.06)
    before=dict(brightness=0.,reverse=2.3,tuft=6.3,mid=4.,light=133.)
    after=dict(brightness=.15,reverse=1.73,tuft=6.0,mid=4.27,light=132.)
    sample=lambda front,x,y:dict(reference=front,right45=x,right90=y)
    a=sample(global_base,before,before)
    assert h.admit(a,sample(global_base,after,after))
    assert not h.admit(a,sample(dict(global_base,held=.128),after,after))
    assert not h.admit(a,sample(global_base,after,before))
    assert not h.admit(a,sample(global_base,after,dict(after,tuft=3.0)))
    assert not h.admit(a,sample(global_base,dict(after,brightness=5.),after))
    with pytest.raises(ValueError):
        h.admit(a,dict(reference=global_base,right45=after))
