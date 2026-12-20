import numpy as np
import pytest
from scripts import nose_tissue as n


def test_nasal_support_stops_at_tip_lip_and_bridge():
    sites=np.array([[8.5,-2.3,118.],[-8.6,-4.4,112.],[0.,-2.,118.],
                    [8.,-14.,110.],[9.,14.,116.],[10.,-4.,92.],[9.,-2.,129.]])
    w=n.fields(sites)
    assert w.shape==(len(sites),2) and w.min()>=0. and w.max()<=1.
    assert w[:2,0].min()>.6 and w[2:].max()==0.


def test_left_and_right_rims_can_be_fit_independently():
    sites=np.array([[8.7,-2.4,116.],[-8.7,-2.4,116.],[.6,9.,118.]])
    rgb=np.tile([.56,.42,.34],(3,1))
    pigment=n.update(sites,{'albedo':rgb},[[0.]*5,[.7,0.,0.,0.,0.]])['albedo']
    assert pigment[0,0]>rgb[0,0] and pigment[0,2]<rgb[0,2]
    assert np.array_equal(pigment[1:],rgb[1:])
    with pytest.raises(ValueError):
        n.update(sites,{'albedo':rgb},np.full((2,5),6.))


def test_light_response_uses_no_held_photographic_samples():
    rng=np.random.default_rng(711)
    h,w=52,63
    base=rng.uniform(.24,.6,size=(h,w,3))
    response=rng.uniform(-.045,.045,size=(5,h,w,3))
    weights=np.array([.23,.66,.17,.84,.37])
    photo=base+np.einsum('i,ijkl->jkl',weights,response)
    valid=(rng.random((h,w))>.25).astype('f')
    result,proof=n.estimate(photo,base,response,valid)
    assert np.max(abs(weights-result))<.06 and proof['predicted']<proof['control']*.09
    photo[valid==0]=1.
    again,_=n.estimate(photo,base,response,valid)
    assert np.allclose(result,again)
    with pytest.raises(ValueError):
        n.estimate(photo,base,response*0.,valid)


def test_each_side_has_to_confirm_a_material_change():
    base=dict(delta=9.,rim=5.,wide=3.,edge=2.,light=.03,loss=.28)
    a={part:[base,base] for part in ('fit','held')}
    b={part:[{k:v*.82 for k,v in base.items()} for _ in range(2)] for part in a}
    assert n.better(a,b)
    b['held'][1]['edge']=2.9
    assert not n.better(a,b)


def test_reserved_alar_pixels_do_not_enter_fit_via_gradients():
    h,w=96,180
    y,x=np.mgrid[:h,:w]
    goals=np.stack([np.sin(x/8.),np.sin(y/9.),np.sin((x+y)/6.)],-1)*.08+.35
    held=(x//4+2*(y//4))%5==3
    parts=[]
    for u in (36,140):
        d=np.hypot(x-u,y-47)
        parts.append(dict(delta=(d<13),rim=(d>=13)&(d<19),wide=(d>=19)&(d<29)))
    test=goals*.94
    a=n.score(goals,test,parts,held,1.)
    test[held]=.03
    b=n.score(goals,test,parts,held,1.)
    assert a['fit']==b['fit'] and a['held']!=b['held']
    assert not n.better(a,b)


def test_fit_not_allowed_to_use_validation_for_choice():
    def row(v):
        return [dict(loss=v)]*2
    a=[dict(fit=row(.15),held=row(.12)),dict(fit=row(.13),held=row(.125))]
    assert n.choose(a)==1
