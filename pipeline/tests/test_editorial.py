"""Thin-lens camera and per-eye exposure diagnostics for photographic trials."""
import numpy as np
import pytest
from scripts import editorial as studio


def test_focus_is_measured_on_the_actual_world_surface():
    pupil=np.array([[.029,-.088,.034],[.031,-.088,.035],[.030,-.088,.033]])
    ray=np.array([.40,-.91,.025])
    pos=np.array([.21,-.749,.024])
    measured=studio.focus(pos,ray,pupil,0.)
    assert measured==pytest.approx((pos-pupil.mean(0))@ray/np.linalg.norm(ray))
    assert studio.focus(pos,ray,pupil,1.7)==pytest.approx(measured+.0017)
    for bad in [np.zeros(3),-ray]:
        with pytest.raises(ValueError):
            studio.focus(pos,bad,pupil,0.)


def test_optical_blur_responds_to_focus_and_aperture():
    z=.68
    assert studio.defocus(z,z,97,4.,4096)==pytest.approx(0.)
    assert studio.defocus(z-.03,z,97,5.6,4096)>studio.defocus(z+.03,z,97,5.6,4096)>0
    assert studio.defocus(z+.03,z,97,11.2,4096)*2==pytest.approx(studio.defocus(z+.03,z,97,5.6,4096))
    for invalid in [.076,0.,-.1,np.inf]:
        with pytest.raises(ValueError):
            studio.defocus(invalid,z,97,4.,4096)


def test_exposure_checker_distinguishes_a_catchlight_and_a_burnt_lens():
    crop=np.full((70,124,3),26,dtype='uint8')
    pupil=np.zeros(crop.shape[:2],bool)
    pupil[19:39,47:66]=True
    dark=studio.iris(crop,pupil)
    crop[26:29,56:58]=201
    wet=studio.iris(crop,pupil)
    crop[9:60,:]=253
    bad=studio.iris(crop,pupil)
    assert wet['spark']>dark['spark']
    assert bad['clipped']>.3 and not dark['clipped']
    with pytest.raises(ValueError):
        studio.iris(crop,~np.ones_like(pupil))


def test_new_cameras_preserve_eye_focus_and_lighting_is_monotone():
    cases=studio.cases()
    assert len({a['key'] for a in cases})==len(cases)>=4
    for s in cases:
        assert 85<=s['lens']<=135 and 3.5<=s['aperture']<11.
        assert s['distance']>.6 and abs(s['azimuth'])<=30.
        assert s['near']==('L' if s['azimuth']>0 else 'R')
        assert len(s['lights'])>=3
        for item in s['lights']:
            assert item['w']>0 and min(item['size'])>.1 and max(item['rgb'])<=1

def reading():
    return dict(identity=.865,parts={'R':dict(spark=86.,median=43.,clipped=0.,highlight=.035),
        'L':dict(spark=89.,median=42.,clipped=0.,highlight=.04)},
        face_median=162.,contrast=83.,skin_burn=0.,hair_glare=189.,edge=.023,
        near='R',far_blur=10.5,cheek_range=36.,face_count=1)


def test_layered_feedback_preserves_pose_and_eye_target():
    src=studio.cases()[0]
    old=reading()
    old['near']=src['near']
    adjusted=studio.adjust(src,old,1)
    assert adjusted['azimuth']==src['azimuth'] and adjusted['target']==src['target']
    assert adjusted['distance']>src['distance']
    assert adjusted['aperture']>src['aperture']
    light=lambda d:next(i for i in d['lights'] if i['name']=='Edge')
    assert light(adjusted)['w']<light(src)['w']
    assert adjusted['lights'] is not src['lights']
    assert src==studio.cases()[0]


def test_exposure_score_never_accepts_a_burnt_lens_or_failed_detector():
    ok=reading()
    assert studio.eligible(ok)
    for k,number in [('skin_burn',.05),('face_count',0),('identity',.15),('edge',0.)]:
        assert not studio.eligible(dict(ok,**{k:number}))
    ruined=reading()
    ruined['parts']['L']['clipped']=.39
    assert not studio.eligible(ruined)
    assert studio.cost(ruined)>studio.cost(ok)

def test_batch_feedback_requires_evidence_and_halts_at_a_plateau():
    opts=studio.cases()
    roots={t['key']:t for t in opts}
    scores={k:dict(accepted=True,cost=float(i)/20,reading=reading()) for i,k in enumerate(roots)}
    pick=studio.shortlist(roots,scores)
    assert len(pick)==3 and len(set(pick))==3
    assert any(not roots[k]['glasses'] for k in pick)
    assert {roots[k]['near'] for k in pick if roots[k]['glasses']}=={'L','R'}
    old=dict(accepted=True,cost=.202,reading=reading())
    stale=dict(old,cost=.2017)
    new=dict(old,cost=.1955)
    bad=dict(new,accepted=False,cost=.104)
    assert studio.accept(old,stale) is False and studio.accept(old,bad) is False
    assert studio.accept(old,new) is True
    regressed=dict(new,reading=dict(reading(),identity=.710))
    assert not studio.accept(old,regressed)
