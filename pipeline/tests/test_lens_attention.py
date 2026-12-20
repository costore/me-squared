import numpy as np
import pytest
from scripts.lens_attention import crop, correspondences, calibrate, remedy, angles


def test_crop_transform_has_consistent_pixel_centres_and_side():
    c=np.array([175.4,258.9])
    q=np.array([[32.,32.],[.5,32.],[32.,63.5]])
    for side in ('R','L'):
        m=crop(c,212.,.0,side)
        points=correspondences(m,q)
        assert np.allclose(points[0],c)
        assert np.sign(points[1,0]-c[0])==(1 if side=='R' else -1)
        assert points[2,1]==pytest.approx(c[1]+31.5*212/64.)


def test_control_exposures_recover_angular_error_even_with_scale_bias():
    gestures=angles(.078)
    transfer=np.array([[66.,1.8],[-1.32,-57.]])
    shift=np.array([-1.21,.35])
    predicted=gestures@transfer+shift
    estimate=calibrate(gestures,predicted,limit_px=.62)
    assert np.allclose(estimate['matrix'],transfer) and estimate['supported']
    actual=np.array([.023,.055])
    correction=remedy(estimate,actual@transfer,6.,1.)
    assert np.allclose(correction,actual,atol=.001)
    assert np.linalg.norm(remedy(estimate,actual@transfer*4,4.,1.))<=np.deg2rad(4.0001)


def test_bad_diagonal_control_or_impossible_scale_blocks_guidance():
    gestures=angles(.078)
    p=gestures@np.diag([55.,-62.])
    p[-2:]+=[3.,-.41]
    for q in [p,gestures*3.,gestures@np.diag([73.,65.])]:
        check=calibrate(gestures,q,limit_px=.56)
        assert not check['supported']
        assert np.allclose(remedy(check,np.array([2.5,-.5]),5.,1.),0.)


def test_rgb_lens_model_has_verified_trained_outputs():
    from scripts.lens_attention import Iris
    model=Iris()
    y=model.detect(np.full((64,64,3),166,dtype='uint8'))
    assert y.shape==(5,2) and np.isfinite(y).all()


def test_dark_occluded_limbal_edge_measures_visible_iris_and_discards_glints():
    from scripts.lens_attention import recover_arc
    y,x=np.mgrid[:86,:121]
    radius=np.hypot(x-60.,y-32.)
    mask=(np.abs((x-60.)/55.)**2+((y-44.)/16.)**2)<1.
    rng=np.random.default_rng(5713)
    gray=.29-.23/(1.+np.exp(np.clip((radius-22.)/.69,-16,16)))+rng.normal(size=mask.shape)*.008
    gray[((x-66.)**2+(y-41.)**2)<3.1**2]=1.
    gray[~mask]=.48
    center,report=recover_arc(gray.astype('f'),mask,[58.,42.,23.])
    assert np.linalg.norm(center[:2]-[60.,32.])<1.52
    assert abs(center[2]-22.)<1.26
    assert report['coherence']>.32


def test_disagreement_with_an_occluding_reflection_does_not_cause_squint():
    from scripts.lens_attention import fuse
    J=np.array([[76.,.2],[.24,-78.]])
    m=calibrate(angles(.09),angles(.09)@J,1.)
    observations=[dict(tracker=m,edge=m,tracker_px=[0.,-5.],edge_px=[-.4,-10.],edge_confidence=.69),
                  dict(tracker=m,edge=m,tracker_px=[-7.,-2.],edge_px=[.7,-10.],edge_confidence=.74)]
    v=fuse(observations,dict(prior=.11,gain=.94,maximum_deg=7.7,floor_px=.32))
    assert np.max(abs(v[:,0]))<.022
    assert abs(v[0,1]-v[1,1])<.013 and np.min(v[:,1])>.083


def test_only_rendered_eye_region_is_replaced_in_diagnostic_batch():
    from scripts.lens_attention import composite_control
    base=np.full((25,41,3),37,np.uint8)
    control=np.full_like(base,40)
    mix=composite_control(base,control,[[12.,8.,4.]])
    assert (mix[7:9,10:12]==40).all() and (mix[19:]==37).all()
    assert np.all(base==37)


def test_rb_catchlight_induced_disagreement_is_reported_by_modality():
    from scripts.lens_attention import errors
    src=[dict(tracker=[409.,211.],edge=[407.,206.,29.]),dict(tracker=[807.,223.],edge=[811.,218.,28.])]
    pred=[dict(tracker=[412.,215.],edge=[409.,206.,29.]),dict(tracker=[800.,223.],edge=[810.,220.,28.])]
    e=errors(src,pred)
    assert np.allclose(e['tracker_px'],[5.,7.]) and np.allclose(e['edge_px'],[2.,np.sqrt(5.)])
    assert np.allclose(e['edge_vertical_error'],[0.,2.])
    assert errors(src,src)['score']==0.


def test_distorted_iris_material_ids_recover_center_when_occluded_by_lids():
    from scripts.lens_attention import material_edges
    x,y=np.meshgrid(np.arange(181),np.arange(96))
    aperture=(x-90.)**2/71**2+(y-46.)**2/18**2<1.
    iris=(x-91.)**2+(y-42.)**2<26.7**2
    pupil=(x-91.)**2+(y-42.)**2<11.3**2
    image=np.stack([aperture&~iris,aperture&iris&~pupil,pupil&aperture],2).astype('f')
    center=material_edges(image,[[90.,48.,27.]])[0]
    assert np.allclose(center[:2],[91.,42.],atol=.44)
    assert abs(center[-1]-26.7)<.39


def test_vertical_consensus_must_not_rely_on_a_failed_optical_probe():
    from scripts.lens_attention import fused_observation
    t=angles(.088)
    bad=calibrate(t,t*2.,.6)
    good=calibrate(t,t@np.diag([76.,-83.]),.6)
    obs=dict(edge=bad,edge_px=np.array([2.,-14.]),tracker=bad,tracker_px=np.array([-7.,-5.]),edge_confidence=.81)
    target=np.array([807.,762.,29.])
    loc=np.array([805.,775.,28.])
    reject=fused_observation(obs,bad,loc,target,[804.,775.,29.])
    assert not reject['edge']['supported']
    ok=fused_observation(obs,good,loc,target,[804.,775.,29.])
    assert ok['edge']['supported'] and ok['edge_px'][1]<-6.
    assert abs(ok['edge_px'][0])<1.5
