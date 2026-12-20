import numpy as np
import pytest
from scripts import pad_fittings as p


def parts():
    def surface(a,z,r,n):
        t=np.arange(n)*2*np.pi/n
        return np.stack([a[:,None]+r[:,None]*np.cos(t),
                         z[:,None]*np.ones_like(t),r[:,None]*np.sin(t)],axis=2).reshape(-1,3)
    t=np.linspace(0.,1.,96)
    return {'Pad socket':surface(np.zeros(7),np.linspace(0.,1.21,7),np.ones(7),56),
        'Pad screw':surface(np.zeros(6),np.linspace(1.,1.665,6),np.ones(6)*.71,56),
        'Pad arm':surface(1.-t,np.linspace(6.,.8,96),t*0.+.32,20)}


def test_sizing_anchors_weld_and_silicone_and_preserves_mesh_order():
    base=parts()
    first=p.reshape(base,p.OPT['trials'][0])
    for key in base:
        np.testing.assert_allclose(first[key],base[key],atol=1.e-8)
    result=p.reshape(base,p.OPT['trials'][2])
    assert np.ptp(result['Pad screw'][:,0])>np.ptp(base['Pad screw'][:,0])
    np.testing.assert_allclose(base['Pad arm'][:40],result['Pad arm'][:40])
    np.testing.assert_allclose(base['Pad socket'][:56],result['Pad socket'][:56])
    for key in base:
        assert result[key].shape==base[key].shape
        assert np.max(np.linalg.norm(result[key]-base[key],axis=1))<1.41
    stable=parts()
    stable['Pad arm']=stable['Pad arm'][:-1]
    with pytest.raises(ValueError):
        p.reshape(stable,p.OPT['trials'][2])
    with pytest.raises(ValueError):
        p.reshape(base,[4.]*len(p.OPT['trials'][2]))


def test_contacts_require_real_screw_and_arm_links_without_any_lens_crossing():
    tally=dict(joins=[3,151,37,42],lens=[0,0,0],bevel=[0,0,0],rim=[0,0])
    assert p.physical(tally)
    assert not p.physical(dict(tally,joins=[3,151,0,42]))
    assert not p.physical(dict(tally,lens=[1,0,0]))
    assert not p.physical(dict(tally,bevel=[0,0,1]))


def test_cannot_approve_a_bad_protrusion_or_a_single_strong_side():
    a=dict(cost=1.,sides=[1.,1.],head=1.,stem=1.)
    b=dict(cost=.91,sides=[.89,.93],head=.92,stem=.88)
    assert p.improves(a,b)
    assert not p.improves(a,dict(b,sides=[.72,1.04]))
    assert not p.improves(a,dict(b,head=1.))
    assert not p.improves(a,dict(b,stem=1.13))
    assert not p.improves(b,a)
    before=dict(fit=a,held=a)
    both=dict(fit=b,held=b)
    wrong=dict(fit=dict(b,cost=.84),held=a)
    assert p.choose([before,both,wrong])==0
    assert p.choose([before,both])==1
