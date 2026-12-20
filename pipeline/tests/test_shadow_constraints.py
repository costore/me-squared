import numpy as np
import pytest
from scripts.shadow_constraints import operator,correct,contrast,bounded,eligible
from scripts.spectral_balance import colour,rebalance
from scripts.irradiance import display


def test_contrast_operator_matches_blurred_sampled_sections():
    from scripts.practicals import sections,scan,darkness
    from scripts.regions import blur
    segments=[dict(polyline=[[62,45],[85,57],[110,55],[121,57]],width=8,strength=.7),
              dict(polyline=[[72,91],[93,96],[136,96]],width=9,strength=.5)]
    size=(160,140)
    w=operator(segments,size,.86)
    assert w.shape==(2,size[1],size[0])
    np.testing.assert_allclose(w.sum(axis=(1,2)),0.,atol=1.e-6)
    y=np.random.default_rng(503).uniform(size=size[::-1]).astype('f')
    obs=np.einsum('vij,ij->v',w,y)
    for i,b in enumerate(segments):
        pts,_,u,_=sections([b],.86)
        actual=darkness(scan(blur(y,.86*2),pts),u).mean()
        assert abs(actual-obs[i])<2.e-5


def test_update_response_recovers_real_secant_and_stays_continuous_when_zero():
    rng=np.random.default_rng(53)
    H=rng.random((14,15,3,5))*.11
    fixed=rng.random((14,15,3))*.18
    delta=rng.uniform(-.3,.3,(5,3))
    origin=fixed+H.sum(3)
    observed=origin+np.einsum('hwci,ic->hwc',H,delta)+.0021
    a,b=correct(fixed,H,delta,observed-origin,1.)
    np.testing.assert_allclose(a+b.sum(3),origin,atol=1.e-8)
    np.testing.assert_allclose(a+np.einsum('hwci,ic->hwc',b,1.+delta),observed,atol=1.e-7)
    u,v=correct(fixed,H,np.zeros_like(delta),observed-origin,1.)
    np.testing.assert_allclose(u,fixed)
    np.testing.assert_allclose(v,H)


def synthetic():
    rng=np.random.default_rng(78)
    field=rng.random((52,3,5))*.026
    fixed=rng.random((52,3))*.2+.04
    m=rng.normal(size=(2,52))/20.
    m-=m.mean(1,keepdims=True)
    return np.r_[rng.normal(size=15)*.1,.12],dict(field=field,fixed=fixed,operator=m),dict(gamma=.64,exposure=.02)


def test_each_arc_gets_an_independent_exact_differential():
    x,data,camera=synthetic()
    score,grad=contrast(x,data,camera)
    for k,line in enumerate(np.eye(len(x))):
        h=1.e-6
        a,b=(contrast(x+i*h*line,data,camera)[0] for i in (1,-1))
        np.testing.assert_allclose((a-b)/(2*h),grad[:,k],rtol=1.e-4,atol=1.e-9)


def test_only_deficits_are_penalized():
    x,data,camera=synthetic()
    value=contrast(x,data,camera)[0]
    assert bounded(x,data,camera,value-.1,13.)[0]==0.
    v,g=bounded(x,data,camera,value+np.array([.04,-.02]),13.)
    assert np.isclose(v,.5*13*.04**2)
    np.testing.assert_allclose(g,-.04*13*contrast(x,data,camera)[1][0])


def test_one_sided_shadow_regression_is_not_averaged_out():
    start=dict(absolute=.07,broad=.08,colour=.03,clip=.01,lab=3.45,shadow=.13,bands=[38.,45.])
    trial=dict(start,lab=3.30,shadow=.126,bands=[39.,45.17])
    assert eligible(start,trial,.1)
    assert not eligible(start,dict(trial,bands=[51.,44.91]),.1)
    assert not eligible(start,dict(trial,lab=3.51),.1)


def test_operator_error_is_accepted_only_on_actual_held_exposure():
    from scripts.shadow_constraints import verified
    start=dict(absolute=.07,broad=.08,colour=.03,clip=.01,lab=3.45,shadow=.13)
    trial=dict(start,lab=3.3,shadow=.126)
    diag=dict(delta_e=np.array([[3.46],[3.3]]),aligned=[.91,.91],dino=[.073,.072])
    scores=dict(contrasts=[[61.,20.,55.],[39.,20.,43.],[39.9,19.,43.5]],band_error=[17.,16.],
                baseline=start,measured=trial,**diag)
    assert verified(scores,.03)
    scores['contrasts'][2][2]=42.96
    assert not verified(scores,.03)
    scores['contrasts'][2][2]=44.
    scores['dino'][1]=.083
    assert not verified(scores,.03)
