"""The packed photo scene and each plate must use the accepted view transform."""
from copy import deepcopy
import pytest
from scripts import response_sync as sync


def input_pair():
    fit=dict(gamma=.64012052118,exposure=.1086591113)
    camera=dict(gamma=.640120506,exposure=.10865911096,transform='Standard',look='None')
    old=dict(gamma=.631094396,exposure=.10865911096)
    return fit,camera,old


def test_live_accepted_settings_supersede_stale_initial_capture():
    fit,camera,old=input_pair()
    before=deepcopy(old)
    report=sync.declare(fit,camera,old)
    assert report['stored']==before and old==before
    assert report['changed'] and report['effective']==camera
    assert not sync.declare(fit,camera,dict(fit))['changed']
    for key,value in [('gamma',.633),('exposure',.13),('gamma',float('nan')),
                      ('look','Very High Contrast'),('transform','AgX')]:
        with pytest.raises(ValueError):
            sync.declare(fit,dict(camera,**{key:value}),old)


def test_response_is_checked_after_save_and_on_every_plate():
    fit,camera,old=input_pair()
    report=sync.declare(fit,camera,old)
    report.update(source='native-digest')
    assert sync.aligned(report,fit,camera)
    assert not sync.aligned(report,fit,dict(camera,**old))
    assert not sync.aligned(report,fit,dict(camera,exposure=.10))
    assert not sync.aligned(report,fit,dict(camera,transform='AgX'))
    assert not sync.aligned(None,fit,camera)
    with pytest.raises(ValueError):
        sync.declare(dict(gamma=.63),camera,old)


def test_publication_and_finalist_stages_bind_the_same_calibration_scripts():
    from scripts.pipeline import plan
    stages={s.label:{p.name for p in s.files} for s in plan()}
    for key in ('cross_scale','studio','assembly'):
        assert {'response_sync.py','probe_response_sync.py','blender_response.py'}<=stages[key]


def test_legacy_publication_cannot_be_inherited_without_camera_proof():
    fit,camera,old=input_pair()
    meta=dict(version='candidate',camera_response=dict(sync.declare(fit,camera,old),scripts=sync.protocol(),
              source='original',version='candidate'),verified=['ASSET_OK','RESPONSE_OK'],
              origin=dict(parent='original'))
    assert sync.verified(meta,fit)
    assert not sync.verified(dict(meta,version='other'),fit)
    assert not sync.verified(dict(meta,verified=['ASSET_OK']),fit)
    assert not sync.verified(dict(meta,origin=dict(parent='different')),fit)
    assert not sync.verified(dict(meta,camera_response={}),fit)
