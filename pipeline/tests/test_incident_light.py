import numpy as np
import pytest
from scripts import incident_light as l


def test_block_wrong_exposure_and_wrong_polarity_of_light():
    test=np.array([[.73,.46,.32],[.23,.43,.26],[.51,.37,.43],[.41,.42,.38]])
    obs=l.certify(test*.995,test)
    assert obs['ok'] and obs['max_relative']<.006
    assert not l.certify(test*1.23,test)['ok']
    assert not l.certify(test[::-1],test)['ok']
    with pytest.raises(ValueError):
        l.certify(test[:1],test)


def test_meter_computes_positive_exposure_only_from_training_pixels():
    rng=np.random.default_rng(23)
    target=rng.uniform(.12,.51,(440,3))
    seen=target*.68
    fit=np.arange(len(target))%4!=0
    r=l.update(seen,target,fit)
    assert r['held']<1.e-5 and r['fit']<1.e-5
    assert r['ratio']==pytest.approx(1/.68)
    seen[~fit]=target[~fit]
    alt=l.update(seen,target,fit)
    assert alt['ratio']==r['ratio'] and alt['held']>.3
    with pytest.raises(ValueError):
        l.update(seen,target,~np.ones_like(fit))


def test_forward_render_acceptance_needs_both_face_and_optical_checks():
    old=dict(held=.32,fit=.26,identity=.742,mp=2.16,burn=.001,shadow=.04,eyes=7.,skin=5.)
    good=dict(old,held=.26,fit=.21,identity=.744)
    assert l.better(old,good)
    assert not l.better(old,dict(good,identity=.648))
    assert not l.better(old,dict(good,eyes=12.))
    assert not l.better(old,dict(good,burn=.031))
    assert not l.better(old,dict(good,held=.324))


def test_full_scale_candidates_come_from_fit_only_and_keep_control():
    def make(key,x,held):
        return dict(name=key,observed=dict(fit=x,held=held),light=dict(gain=1.,tint=[1.,1.,1.]),
                       proposal=dict(ratio=.9,tint=[.97,1.,1.07]))
    rows={v['name']:v for v in (make('loft_020',.65,.19),make('loft_006',.53,.78),
                               make('octabox_101',.48,.71),make('octabox_051',.7,.21))}
    selected=l.choices(rows)
    assert set(selected)=={'loft_006','octabox_101'}
    assert l.corrected(rows['loft_006'])['gain']==.9
    rows['loft_006']['observed']['held']=7.
    assert selected==l.choices(rows)
    assert rows['loft_006']['light']['gain']==1.
    with pytest.raises(ValueError):
        l.choices({'loft_006':rows['loft_006']})


def test_full_sensor_retry_preserves_failed_reference_with_no_pixel_substitution(tmp_path):
    import cv2 as cv
    from scripts.common import digest,read
    attempts=[]
    def expose(path):
        attempts.append(path)
        path.mkdir(parents=True,exist_ok=True)
        y=np.full((250,256,3),55,dtype='u1')
        if path.name=='first':
            y[-80:,0:79,0]=np.random.default_rng(5).integers(0,255,(80,79))
        if not (path/'matched.png').exists():
            cv.imwrite(str(path/'matched.png'),y)
    src=tmp_path/'first'
    t=l.clear_exposure(src,expose)
    assert t!=src and attempts==[src,t]
    audit=read(src/'color-failure.json')
    assert audit['sha']==digest(src/'matched.png')
    assert audit['next']==t.name
    assert not audit['mask']['ok']
    assert l.clear_exposure(src,expose)==t
    with pytest.raises(ValueError):
        l.clear_exposure(src,expose,retries=0)
