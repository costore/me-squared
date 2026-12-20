"""Colour decisions should follow measured light, preserve dark irides and require proof."""
import numpy as np
import pytest
from scripts import iris_flash as m


def test_exposure_sum_requires_camera_registration():
    rng=np.random.default_rng(8)
    fields={k:rng.random((20,16,3)) for k in 'abc'}
    q=m.compose(fields,dict(a=.2,b=.9,c=2))
    assert np.allclose(q,fields['a']*.2+fields['b']*.9+fields['c']*2)
    with pytest.raises(ValueError):
        m.compose(fields,dict(a=.2,b=.9))
    with pytest.raises(ValueError):
        m.compose(fields,dict(a=.2,b=.9,c=-.7))


def test_projection_rejects_displaced_camera_and_accepts_a_cropped_sensor():
    a=1000
    pose=dict(resolution=[a,650],position_m=[0,0,0],lens_mm=70,camera_matrix=np.eye(4).tolist())
    assert m.registration(pose,dict(pose,resolution=[4096,2662]))
    assert not m.registration(pose,dict(pose,lens_mm=86))
    assert not m.registration(pose,dict(pose,resolution=[1333,650]))


def test_darker_or_brighter_than_source_are_both_costly():
    target={'median':.062,'near_black':.049,'cluster':.017,'peak':.42,'active':.067}
    ideal={'median':.06,'near_black':.052,'cluster':.014,'peak':.56,'active':.052}
    assert m.appearance(ideal,target)<m.appearance(dict(ideal,median=.133),target)
    assert m.appearance(ideal,target)<m.appearance(dict(ideal,median=.022),target)
    assert m.appearance(ideal,target)<m.appearance(dict(ideal,cluster=.09),target)
    with pytest.raises(ValueError):
        m.appearance(dict(ideal,peak=float('nan')),target)


def test_redistribution_protects_sclera_and_skin_individually():
    good=dict(score=.2,aperture=dict(median=.054,near_black=.064,cluster=.012,
                     active=.083,peak=.525),iris_shape=.75,skin=4.,tint=.027,
                     sclera=.19,detail=1.12,clip=.0)
    assert m.accept(good,.5)
    for key,value in [('skin',18.),('tint',.11),('sclera',.39),('clip',.04),
                      ('detail',.63),('iris_shape',.42)]:
        assert not m.accept(dict(good,**{key:value}),.5)
    assert not m.accept(dict(good,aperture=dict(good['aperture'],median=.142)),.5)
    assert not m.accept(good,.205)


def test_power_budget_rejects_unused_lamps_and_nonfinite_coefficients():
    from scripts.front_reflection import OPT as lamps
    names=lamps['lights']
    base=m.dials({},names)
    assert all(v==1. for v in base.values())
    assert m.dials({'Dome':.55},names)['Dome']==.55
    with pytest.raises(ValueError):
        m.dials({'alien':.25},names)
    with pytest.raises(ValueError):
        m.dials({'Opal':float('nan')},names)


def test_dark_iris_detail_not_rewarded_for_a_featureless_softbox():
    y,x=np.mgrid[:350,:440]
    region=((x-220)**2+(y-166)**2<120**2)
    a=.049+.013*np.sin(x*.34)+.009*np.cos(y*.18)
    b=np.full_like(a,.049)
    b[(x-220)**2+(y-166)**2<26**2]=.74
    a[(x-220)**2+(y-166)**2<26**2]=.74
    assert m.detail(a,region,2240)>m.detail(b,region,2240)+.001
    with pytest.raises(ValueError):
        m.detail(a,~np.ones_like(region),2240)


def test_finalist_must_repeat_at_both_distances():
    good=dict(approved=True,score=.4)
    better=dict(approved=True,score=.32)
    bad=dict(approved=False,score=.28)
    assert m.best({'a':good,'b':better},{'a':good,'b':bad})=='a'
    assert m.best({'a':good},{'a':bad}) is None
    assert m.best({'a':bad},{'a':good}) is None
    with pytest.raises(ValueError):
        m.best({'a':good},{'c':better})
