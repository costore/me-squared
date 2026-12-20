import pytest
import numpy as np
from scripts import front_reflection as f


def test_reflection_edge_has_fixed_control_and_can_distinguish_ramp():
    y,x=np.mgrid[:154,:167]
    before=140.+x*.071+y*.025
    panel=(x>=66.)&(x<=97.)
    changed=before+panel*12.
    soft=before+np.exp(-.5*((x-81.)/14.)**2)*12.
    cfg=dict(a=[65,23],b=[65,131],reach=12.,width=3.)
    a=f.gradient(before,changed,cfg)
    b=f.gradient(before,soft,cfg)
    c=f.gradient(before,before+10.,cfg)
    assert a['strength']>b['strength']>c['strength']
    assert a['step']>8. and abs(c['step'])<.0001
    with pytest.raises(ValueError):
        f.gradient(before,soft,dict(cfg,b=[65,24]))
    with pytest.raises(ValueError):
        f.gradient(before,soft[:5],cfg)


def test_light_attribution_requires_an_observable_change():
    frame=np.zeros((36,64))
    panel=frame.copy()
    panel[:,10:42]=1.
    left=frame+.3
    mask=np.zeros_like(panel,bool)
    mask[:,36:40]=True
    outside=np.zeros_like(mask)
    outside[:,45:49]=True
    v=f.explain(dict(panel=panel,fill=left),mask,outside)
    assert v['source']=='panel' and v['fraction']>.999
    assert not f.explain(dict(soft=left),mask,outside)['source']
    with pytest.raises(ValueError):
        f.explain(dict(glint=panel),mask,mask)


def test_falloff_rejects_missing_glint_or_shifted_skin():
    x=dict(step=15.,strength=3.,core=8.)
    y=dict(step=7.,strength=1.75,core=6.)
    z=dict(outside=.3,iris=.8,glint=.95)
    assert f.qualified(x,y,z)
    assert not f.qualified(x,y,dict(z,glint=.08))
    assert not f.qualified(x,y,dict(z,outside=4.))
    assert not f.qualified(x,dict(y,strength=2.94),z)
