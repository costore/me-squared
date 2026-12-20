import numpy as np
from scipy.sparse import csc_matrix
from scripts.whorl_fit import mixture,select,detail_error,choose,admissible,calibrate


def test_signed_calibration_retains_shadows_and_direct_glints():
    rng=np.random.default_rng(52)
    x=rng.random((90,110))**4
    from scripts.regions import blur
    y=.36*x+.066*blur(x,3.)
    z=.61*x+.026*blur(x,1.21)
    a=.39*np.ones_like(y)
    black=a-y*.26
    white=black+.26*z
    response,decay,info=calibrate(x,.26*y,.26*z,np.ones_like(x),1.)
    assert abs(response-.36*.26)<.014 and abs(decay-.61*.26)<.014
    assert response>0 and decay>response
    assert info['strokes']>500
    k=mixture(csc_matrix(np.array([[1.,1.,1.],[1.,1.,1.]])),np.array([0.,.48,1.]),response,decay)
    assert k[0,0]>0. and k[1,-1]<0.


def test_discrete_tone_and_path_compete_for_same_observed_stroke():
    A=csc_matrix(np.array([[1.,.0,1.,0.],[.0,1.,0.,1.]]))
    n,k=2,2
    tone=np.array([[0.,.91],[0.,.84]])
    cost=np.array([[.0,.008],[.0,.016]])
    result=select(A,np.array([1.,-.51]),np.ones(2),.6,1.2,tone,cost,
                  np.ones(n)*.01,np.ones(n)*.59,np.ones(n)*1.55,8,163)
    ids,gauge,score=result
    assert set(ids)=={0,1}
    assert (np.diff(score['cost'])<=1.e-7).all() and score['final']<.05
    assert np.min(gauge)>=.59 and np.max(gauge)<=1.55


def test_observations_cannot_leak_from_validation_patch():
    rng=np.random.default_rng(52)
    v=rng.normal(size=(49,60))*.04+.29
    w=np.ones_like(v)
    w[19:30,24:31]=0.
    img=v+.02
    a=detail_error(v,img,w,1.)
    img[w==0.]=.98
    b=detail_error(v,img,w,1.)
    for k in a:
        np.testing.assert_allclose(a[k],b[k],atol=1.e-6)
    assert a['luma']>.015


def test_use_training_block_once_then_reject_if_validation_fails():
    def item(s,t=1.,safety=True):
        a=dict(loss=s,detail=s,luma=s,low=s,light=s,dark=s,power=s)
        return dict(train=a,held=dict(a,loss=t),safe=safety)
    items=[item(1.),item(.91,.9),item(.86,1.2),item(.82,.7,False)]
    assert choose(items)==2
    assert not admissible(items[0],items[2])
    assert admissible(items[0],items[1])
    assert not admissible(items[0],items[3])


def test_sampling_window_is_inside_the_photographic_sensor():
    import pytest
    from scripts.whorl_fit import sensor
    assert sensor([1280,1707],[437,987,896,1420])==[1280,1707]
    with pytest.raises(ValueError):
        sensor([1280,1.15],[437,987,896,1420])
    with pytest.raises(ValueError):
        sensor([1280,1090],[437,987,896,1420])


def test_dispersion_preserves_dark_area_and_unobserved_roots():
    from scripts.whorl_fit import disperse
    rng=np.random.default_rng(172)
    r=rng.uniform(.015,.057,310)
    s=rng.uniform(.72,1.24,310)
    w=rng.uniform(.17,2.,310)
    w[::4]=0
    g=disperse(r,s,w,.49,1.76,.064,1.15,1.)
    np.testing.assert_allclose(g[::4],1.)
    assert np.isclose(w@g,w@s,rtol=.0001)
    assert np.std(r*g)>np.std(r*s)
    assert np.max(g*r)<=.06401 and np.min(g)>=.49
