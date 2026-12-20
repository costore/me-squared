import numpy as np
import pytest
from scripts import follicular as f


def test_symmetric_measurement_recovers_rgb_sensitivity_and_non_linearity():
    rows=np.array(f.schedule())
    rng=np.random.default_rng(6521)
    a=rng.uniform(.1,.68,(12,13,3))
    b=rng.uniform(-.09,.21,(*a.shape,4))
    signal=a+np.einsum('bk,hwck->bhwc',rows[:,:4]-1,b)
    jac,res=f.sensitivity(signal)
    np.testing.assert_allclose(jac,b,atol=1.e-6)
    assert res.max()<1.e-6
    signal[0,1,4]+=.26
    assert f.sensitivity(signal)[1][1,4]>.2


def test_lifted_shaft_tips_no_new_pigment_without_photographic_response():
    w=np.array([[0.,1.,1.,.9],[.95,0,0.,0.]])
    c=np.array([.6,0.,.035,.01])
    b=np.repeat(np.array([.02,.045,.022,.032])[:,None],8,axis=1)
    val=np.array([.71,0.,.9,.005])
    new,d=f.polish(b,c,w,val,.85,1.16)
    assert d[0]==c[0] and d[1]==0. and d[2]>.64 and d[3]<.013
    assert np.max(new)<=.075 and np.all(new>0)
    assert np.allclose(new[:2],b[:2])
    with pytest.raises(ValueError):
        f.polish(b,c,w,val,2.2,1.16)


def test_across_zones_do_not_modify_unobserved_hair():
    p=np.broadcast_to(np.stack([np.arange(11),np.arange(11),np.zeros(11)],axis=1)[None],(7,11,3)).astype('f')
    p[:,:,2]=np.linspace(-.06,.56,11)[None]
    r=np.full((7,11),.029)
    class Contact:
        @staticmethod
        def distance(x):
            return x[...,2],np.broadcast_to(np.float32([0.,0.,1.]),x.shape)
    ctx=dict(p=p,r=r,c=np.full(7,.017),surface=Contact(),weights=np.eye(5,7,dtype='f'),
             light=np.array([.3,.85,0.,1.,.78,.2,0.]))
    q,b,d,m=f.hairs(ctx,2)
    np.testing.assert_array_equal(q[:,0],p[:,0])
    np.testing.assert_array_equal(q[5:],p[5:])
    assert 4.<q[3,-1,0]<8. and q[1,-1,0]>9.
    assert d[1]>.53 and d[0]==.017 and d[3]==.017
    assert np.all(d[5:]==.017) and b[1,0]>r[1,0] and b[3,0]<r[3,0]
    assert m['roots']==7
    for a,b in zip(f.hairs(ctx,0)[:3],(p,r,ctx['c'])):
        np.testing.assert_array_equal(a,b)


def test_sparse_response_uses_only_training_samples_and_stays_near_roots():
    h,w=81,103
    y,x=np.mgrid[:h,:w]
    masks=(x>23)&(x<79)
    kernel=np.exp(-.5*(((x-50)/22)**2+((y-41)/19)**2))*masks
    fit=masks&(y%3!=1)
    valid=np.ones_like(kernel,dtype='f')
    goal=np.full((h,w,3),.4,'f')
    jac=np.zeros((*goal.shape,4),'f')
    jac[:,:,:,:3]=np.eye(3)*.17
    base=goal+kernel[...,None]*np.array([.013,.026,.029])
    field,receipt=f.estimate(goal,base,jac,kernel,fit.astype('f'),1.)
    assert receipt['after']<receipt['before']*.48 and np.median(field[fit,2])<-.041
    assert (np.abs(field)<=np.array(f.OPT['solver']['limits'])+.00001).all()
    assert np.count_nonzero(field[~masks])==0
    goal[~fit]=1.
    field2,_=f.estimate(goal,base,jac,kernel,fit.astype('f'),1.)
    np.testing.assert_allclose(field2,field)


def test_dark_pigment_is_local_to_detected_follicles_and_not_the_lip():
    body=np.ones((89,120),'f')
    body[:25]=0.
    xy=np.array([[32.,43.],[56.,24.],[32.1,45.],[31.,44.],[29.,41.],[32.,48.]])
    pigment=f.locality(xy,body,1.)
    assert pigment.shape==body.shape and pigment[:25].max()==0.
    assert 1.>=pigment[44,32]>.55 and pigment[44,32]>pigment[48,103]+.5


def test_inadequate_local_coverage_is_skipped_and_bad_candidates_cannot_win():
    with pytest.raises(f.Missing):
        f.estimate(np.zeros((15,15,3)),np.ones((15,15,3)),np.ones((15,15,3,4)),
                   np.ones((15,15)),np.zeros((15,15)),1.)
    rows=[dict(fit={'loss':.66},held={'loss':.3}),dict(fit={'loss':.49},held={'loss':.91})]
    assert f.rank(rows)==1


def test_correct_bright_and_dark_whiskers_are_better_than_a_smooth_card():
    r=np.random.default_rng(4316)
    photo=r.uniform(.21,.46,(83,98,3)).astype('f')
    field=np.ones(photo.shape[:2],'f')
    held=np.zeros(field.shape,bool)
    held[:,53:74]=True
    perfect=f.compare(photo,photo,field,held,1.)
    sharp=f.compare(photo,np.full_like(photo,.31),field,held,1.)
    assert perfect['held']['loss']<1.e-7 and sharp['held']['loss']>.08
    photo[held]=.4
    assert sharp['fit']==f.compare(photo,np.full_like(photo,.31),field,held,1.)['fit']
    assert f.acceptable(sharp,perfect)
    bad=dict(perfect,held=dict(perfect['held'],detail=sharp['held']['detail']*1.12))
    assert not f.acceptable(sharp,bad)


def test_blurred_footprint_does_not_apply_tone_to_unobserved_pixels():
    yy,xx=np.mgrid[:42,:39]
    stamps=np.stack([xx*.004,yy*.003,np.zeros_like(xx),xx*.003],-1).astype('f')
    samples=np.array([[6.,10.],[8.,8.],[25.,10.],[45.,60.],[0.,3.]])
    ids=np.arange(5)+7
    trust=np.array([1.,0.,.71,1.,.5])
    index,changes=f.changes(stamps,samples,ids,trust)
    assert index.tolist()==[7,9]
    np.testing.assert_allclose(changes,stamps[[10,10],[6,25]]*np.asarray([1.,.71])[:,None])
    ids[2]=ids[0]
    with pytest.raises(ValueError):
        f.changes(stamps,samples,ids,trust)
