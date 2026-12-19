import numpy as np
import pytest
from scripts import temporal_crop as tc


def test_each_profile_is_measured_independently_and_outliers_are_bounded():
    height=np.arange(27,111,.27)
    base=36+.26*(height-30.)
    wave=base+8.*np.exp(-((height-65.)/7.02)**2)
    diff=tc.regularize(height,wave,5.)
    q=(height>60)&(height<69)
    assert (diff[q]<wave[q]).all()
    assert max(abs(diff[height<38]-wave[height<38]))<.09
    assert min(diff)>34.
    np.testing.assert_allclose(tc.regularize(height,base+4.,6.),base+4.,atol=.034)
    with pytest.raises(ValueError):
        tc.regularize(height[::-1],wave,5.)


def test_outlying_follicles_approach_inferred_edge_without_a_solid_cut():
    n=801
    t=np.linspace(-37,18,n)
    zeros=np.zeros(n)
    rng=np.random.default_rng(53)
    k=tc.shift(t,np.ones(n)*1.25,zeros,rng.standard_normal(n),[.88,.93,.8,.0])
    assert not k[t<-28].any()
    assert np.all(k[t>13]<-1.)
    assert np.std((k+t)[t>12])>.78
    assert np.quantile((k+t)[t>12],.95)<12.
    np.testing.assert_allclose(tc.shift(t,t,t,t,[0,0,0,0]),0.)
    with pytest.raises(ValueError):
        tc.shift(t,t,t,t,[-1,1,1,1])


def test_exposure_correction_is_signed_and_does_not_use_withheld_pixels():
    y,x=np.mgrid[:101,:141]
    w=np.ones_like(x,'f')
    w[(x//21+y//23)%4==0]=0.
    photo=np.float32(.51+0.*x)
    image=np.float32(.56-.115*(x>70))
    error=tc.response(photo,image,w,1.)
    assert (error[:,:36]>.2).all()
    assert (error[:,94:]<-.2).all()
    image[w==0.]=.97
    np.testing.assert_allclose(tc.response(photo,image,w,1.),error,atol=.0001)
    assert np.isfinite(tc.response(photo,image,w*0.,1.)).all()


def test_only_the_front_of_active_temples_moves_and_held_error_matters():
    xyz=np.array([[-63.,62.,63.],[-64.,26.,45.],[2.,82.,75.],[68.,78.,47.],
                  [65.,103.,55.],[64.,91.,-19.]],'f')
    motion=tc.support(xyz,np.array([-.4,0.,3.,5.,0.,-40.]))
    assert motion[0]>.88 and motion[3]>.88
    np.testing.assert_array_equal(motion[[1,2,4,5]],0.)
    a=dict(fit=1.,held=1.,coverage=1.,texture=1.,orientation=1.,left=1.,right=1.)
    b=dict(a,fit=.97,held=.96,texture=.98,coverage=.92)
    assert tc.safe(a,b)
    for key in ['left','right','coverage','texture','fit','held','orientation']:
        assert not tc.safe(a,dict(b,**{key:1.24}))


def test_front_guide_must_be_a_function_of_height():
    trace=np.float32([[44,60],[48,35],[62,20],[79,12],[100,14],[115,25],[123,46],[130,61]])
    y=np.arange(5.,76.)
    for sign in [-1,1]:
        target=tc.edge_x(trace,y,sign)
        assert np.isfinite(target).all()
        if sign<0:
            assert target[35]==pytest.approx(47.2,abs=.2)
        else:
            assert target[41]==pytest.approx(123.,abs=.06)


def test_side_measurement_rejects_good_left_bad_right_and_resists_in_sample_leakage():
    y,x=np.mgrid[:133,:97]
    w=np.ones_like(y,'f')
    test=(x//15+2*(y//18))%5==0
    photo=np.float32(.52+.28*np.sin(.7*x+1.5*y))
    targets=[dict(photo=photo,w=w,test=test,px=1.,area=np.s_[:,:97]),
             dict(photo=photo,w=w,test=test,px=1.,area=np.s_[:,97:])]
    whole=np.hstack([photo-.14,photo-.19]).astype('f')
    a=tc.measurement(whole,targets)
    whole[np.hstack([test,test])]=.0
    b=tc.measurement(whole,targets)
    assert b['fit']==pytest.approx(a['fit'],abs=1.e-6)
    assert b['held']>a['held']
    assert a['right']>a['left']
    assert tc.measurement(np.hstack([photo,photo]),targets)['fit']<1.e-4


def test_tail_guard_is_measured_over_the_same_profile_and_radius():
    noise=np.linspace(-6.,11.,950)
    r=np.full(len(noise),.031,'f')
    s=tc.tail(noise,r,np.ones(len(r),'f'))
    assert tc.tail(.77*noise,r,np.ones_like(r))<.44*s
    assert tc.tail(noise,r*.9,np.ones_like(r))==pytest.approx(.9*s)
    assert tc.tail(noise,r,np.zeros_like(r))==0.


def test_initial_choice_uses_fit_and_tail_not_held_or_the_control():
    a=dict(fit=1.,held=1.,index=0)
    b=dict(a,fit=.93,held=1.03,index=1)
    c=dict(a,fit=.92,held=.89,index=2)
    d=dict(a,fit=.97,held=.91,index=3)
    doc=dict(contact=[dict(ahead_mm2=t) for t in [2.,.18,1.8,.2]])
    assert tc.select([a,b,c,d],doc)==1
    assert tc.select([a,dict(b,held=.85),c,dict(d,held=.03)],doc)==1
    with pytest.raises(tc.Weak):
        tc.select([a,c],doc)
