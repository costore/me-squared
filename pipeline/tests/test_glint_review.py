"""Score a well-exposed corneal reflection above the opaque iris."""
import numpy as np
import pytest
from scripts import glint_review as g


def test_scoring_keeps_a_small_bright_highlight_and_rejects_lost_glints():
    y,x=np.mgrid[:151,:171]
    mask=(x-86.)**2+(y-77.)**2<49**2
    black=np.full(mask.shape,37.,float)
    field=lambda r:np.exp(-((x-72.)**2+(y-69.)**2)/(2*r*r))
    precise=g.catch(black,black+86*field(6.9),mask,1.)
    dull=g.catch(black,black+.05*field(6.9),mask,1.)
    flooded=g.catch(black,black+89*field(33.),mask,1.)
    assert g.eye_cost(precise)<min(g.eye_cost(dull),g.eye_cost(flooded))
    assert .01<precise['bright_fraction']<.11 and precise['glint']>60
    assert not g.good_eye(dull)
    assert g.good_eye(precise)
    with pytest.raises(ValueError):
        g.catch(black,black,np.zeros_like(mask),1.)


def test_lens_meter_separates_a_panel_edge_from_constant_offset():
    p=np.full((132,134),125.)
    m=np.ones(p.shape,bool)
    gradient=p.copy()
    gradient[:,68:]+=34.
    smooth=g.veil(p,p+2.,m,1.)
    edge=g.veil(p,gradient,m,1.)
    assert smooth['gradient']<edge['gradient'] and smooth['tail']<edge['tail']
    with pytest.raises(ValueError):
        g.veil(p,p[1:],m,1.)


def test_selection_requires_a_useful_improvement_and_a_new_seed():
    f=dict(passes=True,score=.326,seed=12)
    old=dict(f,score=.401)
    assert g.better(old,f)
    assert not g.better(old,dict(f,passes=False))
    assert not g.better(old,dict(f,score=.40))
    assert not g.supported(old,f,old,f)
    assert g.supported(old,f,dict(old,seed=19),dict(f,seed=19))
    assert not g.supported(old,f,dict(old,seed=19),dict(f,seed=19,score=.418))


def test_global_guard_checks_face_change_and_preserves_local_iris_contrast():
    from scripts.glint_review import registration,VEIL
    y,x=np.mgrid[:160,:240]
    image=120.+20.*np.sin(x*.42)+15.*np.sin(y*.41)
    values=registration(image,image+.2,np.ones(image.shape,bool),1.)
    assert values['passes'] and abs(values['texture_ratio']-1.)<.00001
    assert not registration(image,image+10.,np.ones(image.shape,bool),1.)['passes']
    assert not registration(image,120.+.3*(image-120.),np.ones(image.shape,bool),1.)['passes']
    with pytest.raises(ValueError):
        registration(image,np.full_like(image,np.nan),np.ones(image.shape,bool),1.)
    if VEIL['eye_weight']>=1:
        raise ValueError('The glass contribution cannot be ignored')


def test_final_gate_refuses_bright_but_square_reflection_and_one_bad_eye():
    stats=dict(pixels=1000,glint=60.,bright_fraction=.25,fourfold=.31,edge=8.)
    eye=dict(R=stats,L=stats)
    soft=dict(stats,fourfold=.16,bright_fraction=.19,edge=6.)
    lens={k:dict(tail=9,mean=2,gradient=1) for k in 'RL'}
    pair=g.consensus(eye,dict(R=soft,L=soft),lens)
    assert pair['passes']
    assert not g.consensus(eye,dict(R=dict(soft,fourfold=.5),L=soft),lens)['passes']
    assert not g.consensus(eye,dict(R=soft,L=dict(soft,glint=24.)),lens)['passes']
    assert not g.consensus(eye,dict(R=soft,L=soft),dict(lens,R=dict(lens['R'],tail=40)))['passes']


def test_reflected_color_is_measured_relative_to_original_opaque_iris():
    y,x=np.mgrid[:150,:170]
    mask=(x-100.)**2+(y-70.)**2<37.**2
    iris=np.ones((*mask.shape,3))*[47.,16.,8.]
    natural=g.color_shift(iris,iris+9.,mask,1.)
    orange=iris+np.array([45.,21.,8.])
    hot=g.color_shift(iris,orange,mask,1.)
    assert natural['p99']<1e-7 and hot['p99']>30
    with pytest.raises(ValueError):
        g.color_shift(iris,orange[:,:,:2],mask,1.)


def test_large_color_gain_is_rejected_and_retained_for_review():
    m=dict(p99=14.,tail=19.,tint=0.004)
    ref={k:m for k in 'RL'}
    base=dict(score=.25,passes=True)
    a=g.color_gate(base,ref,ref)
    b=g.color_gate(base,ref,dict(ref,R=dict(m,p99=35.,tail=46.,tint=.025)))
    assert a['passes'] and not b['passes'] and b['score']>a['score']
    assert b['luma_score']==base['score'] and 'luma_score' not in base


def test_combined_proposals_are_gated_and_unique():
    recipes={'r1':('r1',{}),'r2':('r2',{}),'firm':('base',{'Card':1}),'gentle':('base',{'Card':2})}
    row=dict(passes=True,score=.3,seed=76)
    data={k:dict(row,score=.25) for k in recipes}
    data['base']=row
    data['firm']['passes']=False
    data['r1']['passes']=False
    combos=g.combine(recipes,data,1)
    assert list(combos.values())==[('r2',{'Card':2})]
    assert list(g.finalists(recipes|combos,data|{next(iter(combos)):dict(row,score=.19)},1))==list(combos)
    assert not g.combine(recipes,dict(data,r2=row),1)


def test_full_exposure_cannot_bypass_held_or_incompatible_seed():
    a=dict(passes=True,score=.35,seed=6)
    b=dict(passes=True,score=.31,seed=6)
    a2=dict(a,seed=7)
    b2=dict(b,seed=7)
    a3=dict(a,seed=8)
    b3=dict(b,seed=8)
    p=[(a,b),(a2,b2),(a3,b3)]
    assert g.judged(p)
    assert not g.judged([*p[:2],(a3,dict(b3,passes=False))])
    assert not g.judged([*p[:2],(a,b)])
    assert not g.judged([p[0],(a2,dict(b2,score=.37)),p[2]])
