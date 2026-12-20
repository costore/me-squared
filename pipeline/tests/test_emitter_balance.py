import numpy as np
import pytest
from scripts import emitter_balance as eb


def test_separate_power_and_hue_use_the_actual_sources_with_bounded_flux():
    p=np.array([[0.,0.,0.,0.],[.67,-.11,.21,.24]])
    a=eb.spectrum(p)
    np.testing.assert_allclose(a[0],1.)
    np.testing.assert_allclose(a@eb.LUMA,1.+p[:,0],rtol=1.e-6)
    assert (a>0).all() and a[1,0]<a[1,1]<a[1,2]
    with pytest.raises(ValueError):
        eb.spectrum(np.array([[-.83,.77,.0,.0]]))


def test_no_colour_or_intensity_leak_from_reserved_pixels():
    rng=np.random.default_rng(83)
    h,w,n=48,80,5
    field=rng.uniform(0.,.009,(h,w,3,n))
    radiance=field.sum(-1)+rng.uniform(.010,.018,(h,w,3))
    x=np.zeros((n,4))
    x[0]=[.44,.06,0.,0.]
    x[1,0]=-.21
    truth=eb.display(eb.relight(radiance,field,eb.spectrum(x)),.75,.1)[0]
    valid=(np.indices((h,w))[1]//8)%2==0
    mask=valid.astype('d')
    k1,score=eb.fit(truth,radiance,field,mask,.75,.1,.000000001)
    assert k1[0,0]>.24 and k1[1,0]<-.1
    assert score['fitted']<score['initial']*.11
    truth[~valid]=rng.uniform(.6,1.,truth[~valid].shape)
    k2,_=eb.fit(truth,radiance,field,mask,.75,.1,.000000001)
    np.testing.assert_allclose(k2,k1,atol=1.e-10)


def test_lamp_provenance_and_exact_zero_correction():
    p=np.zeros((5,4))
    coeff=eb.recipe(['panel'+str(i) for i in range(5)],p,.8)
    assert len(coeff)==5 and all(v==[1.,1.,1.] for v in coeff.values())
    with pytest.raises(ValueError):
        eb.recipe(['panel']*5,p,1.)


def test_no_credit_for_the_inclination_on_its_own():
    band=dict(error=22.,edge=12.,shadow=18.,streak=44.,wider=4.)
    original=dict(band=band,left=.083,right=.084,colour=.04,eyes=6.6,details=.009)
    moved=dict(original,band={k:v*.82 for k,v in band.items()})
    fine=dict(moved,eyes=6.44,colour=.038,left=.082,right=.081)
    poor=dict(moved,eyes=6.82,colour=.049,left=.088,right=.089)
    def pair(f,h):
        return dict(fit=f,held=h)
    a,b=pair(original,original),pair(moved,moved)
    assert eb.passed(a,b,pair(fine,fine),True)
    assert not eb.passed(a,b,b,True)
    assert not eb.passed(a,b,pair(fine,poor),True)
    assert eb.passed(b,b,pair(fine,fine),False)
    assert not eb.passed(a,a,pair(dict(fine,band=dict(band,shadow=25.)),fine),False)


def test_screen_uses_training_rows_for_selection_and_does_not_resolve_from_held():
    ref=dict(error=21.,edge=11.,shadow=18.,streak=46.,wider=4.)
    x=dict(band=ref,left=.083,right=.084,colour=.04,eyes=6.6,details=.009)
    raw=dict(x,band={k:v*.87 for k,v in ref.items()})
    a=dict(raw,eyes=6.5,colour=.039,left=.082,right=.082)
    b=dict(raw,eyes=6.4,colour=.038,left=.081,right=.081)
    tests=[dict(fit=s,held=t) for s,t in [(x,x),(raw,raw),(a,a),(b,x)]]
    assert eb.select(tests,[0,1,1,1],True)==3
    assert eb.select(tests[:2],[0,1],True)==0
