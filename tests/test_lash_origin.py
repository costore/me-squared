import numpy as np
import pytest
from scripts import lash_origin as lash


class Plane:
    def distance(self,sites):
        return sites[...,2],np.broadcast_to(np.array([0.,0.,1.]),sites.shape)


def strands(n=52):
    s=np.linspace(0.,1.,17)[None]
    x=np.arange(n)[:,None]*.2+24
    p=np.stack([x+.19*s,-3.134*s+np.zeros_like(x),1.71*s+np.zeros_like(x)-.024],axis=-1)
    r=np.broadcast_to(.045*(1.01-s**2),(n,17))
    return p.astype('f'),r.copy().astype('f')


def test_endcap_perimeter_uses_tangent_frame_instead_of_center():
    p,r=strands()
    ring=lash.cap(p,r,24)
    assert ring.shape==(len(p),24,3)
    d=ring-p[:,0,None]
    assert np.max(abs(np.sum(d*(p[:,1]-p[:,0])[:,None],axis=2)))<1e-5
    assert np.allclose(np.linalg.norm(d,axis=2),r[:,:1],atol=2e-6)
    before=lash.audit(p,r,Plane())
    assert before['center_exposed']==0
    assert before['partial_cap']==len(p)
    assert before['reentry']==0


def test_root_treatment_keeps_tip_and_prevents_visible_endcaps_and_excessive_sink():
    p,r=strands()
    q,h=lash.grow(p,r,Plane(),seed=8152,recipe=(.082,.90,.31,.12,.0))
    assert np.array_equal(q[:,-1],p[:,-1])
    assert np.array_equal(q[:,6:],p[:,6:])
    assert np.max(np.linalg.norm(q-p,axis=-1))<.211
    assert np.min(h)>0.
    assert np.all(h[:,0]<r[:,0])
    assert np.allclose(h[:,7:],r[:,7:])
    info=lash.audit(q,h,Plane())
    assert info['partial_cap']==info['center_exposed']==info['reentry']==0
    assert info['minimum_cover_mm']>.032
    assert info['min_visible_fraction']>.83
    assert np.ptp(h[:,0]/r[:,0])>.037


def test_minimum_clearance_is_independent_of_curve_rotation():
    a=.62
    p,r=strands(9)
    rot=np.array([[np.cos(a),np.sin(a),0],[-np.sin(a),np.cos(a),0],[0.,0.,1.]])
    x=lash.audit(p,r,Plane())
    y=lash.audit(p@rot,r,Plane())
    assert abs(x['minimum_cover_mm']-y['minimum_cover_mm'])<.001
    p[:,1]=p[:,0]
    with pytest.raises(ValueError):
        lash.cap(p,r,16)


def test_only_upper_lash_roots_are_revised_with_existing_order():
    p,r=strands(22)
    count=dict(lash_upper=7,lash_lower=4)
    q,g=lash.candidate(p,r,Plane(),1,lash.OPT,count)
    assert np.array_equal(p[7:11],q[7:11])
    assert np.array_equal(r[18:],g[18:])
    assert not np.allclose(r[0],g[0])
    assert not np.allclose(p[14],q[14])
    assert np.array_equal(p[:,-1],q[:,-1])
    with pytest.raises(ValueError):
        lash.candidate(p[:-1],r[:-1],Plane(),1,lash.OPT,count)


def test_choose_excludes_a_detached_or_colliding_root_before_reading_left_out_metrics():
    record=dict(index=1,train=.129,held=.143,collision=False,minimum_cover_mm=.041,
       partial_cap=0,min_visible_fraction=.925,reentry=0,submerged=0,risk_margin=0)
    rows=[dict(record,index=0,train=.127,minimum_cover_mm=-.008,partial_cap=1,risk_margin=17),
       record,
       dict(record,index=2,train=.084,collision=True),
       dict(record,index=3,train=.123,minimum_cover_mm=.015),
       dict(record,index=4,train=.088,reentry=1),
       dict(record,index=5,train=.131,held=.041)]
    assert lash.choose(rows)==1
    assert lash.choose([dict(d,held=0.) for d in rows])==1
    assert lash.choose([rows[0],rows[4]])==0


def test_physical_improvement_needs_held_appearance_and_reevaluation():
    start=dict(partial_cap=2,risk_margin=124,held=.032,absolute=.052)
    candidate=dict(partial_cap=0,risk_margin=0,held=.0321,absolute=.051,collision=False,minimum_cover_mm=.044)
    before=dict(held=.0411,absolute=.052)
    after=dict(held=.0414,absolute=.053)
    assert lash.qualified(start,candidate,before,after,.08)
    assert not lash.qualified(start,dict(candidate,collision=True),before,after,.08)
    assert not lash.qualified(start,candidate,before,dict(after,held=.0481),.01)
    assert not lash.qualified(start,candidate,before,after,1.)
    assert not lash.qualified(dict(start,partial_cap=0,risk_margin=0),candidate,before,after,.08)


def test_lash_endcaps_integrated_with_resume_and_supersampled_optical_checks():
    from scripts.pipeline import plan
    rows=plan()
    keys=[s.label for s in rows]
    assert keys.index('depth_response')<keys.index('lash_origin')<keys.index('studio')
    step=rows[keys.index('lash_origin')]
    assert {'probe_cilia.py','lash_origin.py','lash-origin.json','anchor.py'}<=set(p.name for p in step.files)
    assert '34_lash_origin' in {file.name for file in step.managed()}
