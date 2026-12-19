import numpy as np
import pytest
from scripts.cilia import turn_row, profile, choose, visible_moment


def test_curl_keeps_the_insertion_fixed_and_preserves_the_length_of_each_segment():
    n=31
    p=np.zeros((n,17,3))
    p[:,:,0]=np.linspace(11.,37.,n)[:,None]
    p[:,:,2]=np.linspace(5.,9.,17)
    r=np.broadcast_to(np.linspace(.026,.001,17),p.shape[:2])
    rng=np.random.default_rng(919)
    q,s=turn_row(p,r,rng,.31,.076,.11,1.14,.63)
    assert np.allclose(q[:,0],p[:,0])
    length=np.linalg.norm(np.diff(q,axis=1),axis=-1)
    assert np.allclose(length,.25,atol=2.e-6)
    assert np.median(q[:,-1,1])<-.65
    assert np.median(s[:,8])>np.median(r[:,8])
    assert np.all(s[:,0]>0.) and np.all(s[:,-1]<.05*s[:,0])


def test_change_is_mirrored_in_orientation_but_preserves_the_measured_roots():
    x=np.zeros((15,17,3))
    x[:,:,0]=np.linspace(16.,41.,len(x))[:,None]
    x[:,:,2]=np.linspace(.0,6.,17)
    def f(p):
        return turn_row(p,np.full(p.shape[:2],.023),np.random.default_rng(44),.19,.06,.13,1.,.48)[0]
    a=f(x)
    b=f(x*[-1.,1.,1.])
    assert np.allclose(a,b*[-1.,1.,1.])
    assert abs(a[-1,-1,0])>abs(x[-1,-1,0])


def test_validation_favors_coherent_shadows_over_flat_or_occluded_lashes():
    y,x=np.mgrid[:51,:51]
    center=np.exp(-((y-26)/4.)**2)
    w=np.ones_like(center)
    goal=.55-.38*center
    broad=profile(goal,np.full_like(goal,.54),w,1.)
    match=profile(goal,goal,w,1.)
    assert match<broad and visible_moment(np.full_like(goal,.54),goal,center)>0.
    records=[dict(train=.142,test=.134,collision=False),dict(train=.127,test=.119,collision=False),
             dict(train=.122,test=.128,collision=False),dict(train=.081,test=.080,collision=True)]
    assert choose(records)==1


def test_four_rows_keep_blender_index_order_and_proximal_radius_limit():
    from scripts.cilia import flex
    from scripts.common import CONFIG,ROOT,read
    rules=read(ROOT/'configs/cilia.json')
    n=2*(CONFIG['groom']['lash_upper']+CONFIG['groom']['lash_lower'])
    rows=np.zeros((n,17,3))
    rows[:,:,2]=np.linspace(0.,5.,17)
    rows[:,:,0]=np.arange(n)[:,None]-n/2.
    thickness=np.full((n,17),.04)
    v,r=flex(rows,thickness,rules,3)
    assert np.max(r)<=rules['proximal_radius_limit_mm']+1.e-8
    assert v.shape==rows.shape and np.allclose(v[:,0],rows[:,0])
    assert np.allclose(flex(rows,thickness,rules,0)[0],rows)


def test_held_band_tests_see_both_lids_in_each_eye():
    from scripts.cilia import zone
    a=np.zeros((170,400))
    a[54:85,94:174]=1.
    a[61:90,246:319]=1.
    w,held=zone(a,1.,14)
    for z in (np.s_[45:60,90:180],np.s_[79:99,240:315]):
        assert (w*held)[z].sum()>10 and (w*~held)[z].sum()>10
    assert w[:25].sum()<.001 and w[110:].sum()<.001
