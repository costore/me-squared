"""Measure additive Cycles passes under a common camera. Preserve both pupils."""
import numpy as np
import pytest
from scripts import nested_light as n


def test_source_withdrawal_keeps_ambient_and_other_sources():
    signal=np.array([[[.1,.4,.16],[.1,.3,.3]]])
    fixed,fill,room=signal*.7,signal*.17,signal*.13
    fields=n.withdraw(signal,signal-room,signal-fill)
    assert np.allclose(fields[...,0],room)
    assert np.allclose(fields[...,1],fill)
    assert np.allclose(signal-fields.sum(-1),fixed)
    for case in [signal*2.,signal*.01,signal[:,:1],signal*np.nan]:
        with pytest.raises(ValueError):
            n.withdraw(signal,case,signal-fill)


def test_bounded_optical_rig_shared_by_both_eyes():
    panels=['Window bank • 01','Optical slot • 02']
    spec=n.gains(panels,[.11,-.11,.62,-.63],.5)
    assert np.allclose(spec['power'][panels[0]],1.31)
    assert np.allclose(spec['power'][panels[1]],.685)
    assert spec['environment']==pytest.approx(1.055)
    assert spec['fill']==pytest.approx(.945)
    for bad in [[.4,-.31,.99,-1.2],[0,0,0],[2,1,1,1],[0,0,1,np.nan]]:
        with pytest.raises(ValueError):
            n.gains(panels,bad,.5)
    with pytest.raises(ValueError):
        n.gains(panels[:1]*2,np.zeros(4),1.)


def test_ordered_masks_include_real_photo_pupil_and_no_glare_outside():
    shape=(65,215,3)
    ids=np.zeros(shape)
    for x in [59,165]:
        ids[8:51,x-32:x+32,0]=.95
        ids[12:47,x-21:x+21]=[0,.92,0]
        ids[18:36,x-8:x+8]=[0,0,.84]
    ids[:2]=[1,0,0]
    masks=n.regions(ids,[(59,27,21),(165,27,21)])
    assert len(masks)==2
    for values in masks:
        assert not values['white'][:2].any()
        assert not (values['white']&values['iris']).any()
        assert not (values['iris']&values['pupil']).any()
        assert values['pupil'].sum()==288
    with pytest.raises(n.Unavailable):
        n.regions(ids*0.,[(59,27,21),(165,27,21)])
    a,b=n.partitions(shape[:2],1.)
    assert not (a&b).any() and (~(a|b)).sum()>0
    assert all(min((q['pupil']&s).sum() for s in [a,b])>35 for q in masks)


def test_no_average_trade_for_degraded_pupil_or_failed_rim():
    base=dict(pupil=1.,iris=1.,white=1.,surround=1.,tail=1.,profile=1.,loss=1.)
    score={k:[base.copy(),base.copy()] for k in ('fit','held')}
    better=lambda:{k:[{a:v*.94 for a,v in base.items()} for _ in range(2)] for k in ('fit','held')}
    assert n.eligible(score,better())
    assert not n.eligible(score,score)
    for metric in ('loss','pupil','iris','white','surround','profile','tail'):
        trial=better()
        trial['held'][1][metric]=1.24
        assert not n.eligible(score,trial)


def test_optimise_respects_nonlinear_sensor_and_never_uses_reserve():
    from scripts.irradiance import display
    rng=np.random.default_rng(289)
    base=rng.uniform(.12,.3,(26,16,3))
    field=rng.uniform(.012,.049,(*base.shape,5))
    solution=np.asarray([-.17,-.37,.41,.57,.29])
    fixed=base+np.einsum('...k,k->...',field,solution)
    goal=display(fixed,.64,.14)[0]
    active=np.ones(goal.shape[:2])
    active[::2]=0.
    params,record=n.invert(goal,base,field,active,.64,.14,1.e-9)
    assert np.allclose(params,solution,atol=.00026)
    assert record['loss']<record['start']
    goal[::2]=1.
    other,_=n.invert(goal,base,field,active,.64,.14,1.e-9)
    assert np.allclose(params,other)
    with pytest.raises(ValueError):
        n.invert(goal,base,field,-active,.64,.14,1.e-9)


def test_calibrated_regions_must_be_present_in_both_columns():
    blank=np.zeros((4,4),bool)
    with pytest.raises(n.Unavailable):
        n.weights([{k:blank for k in n.OPT['weight']}]*2,~blank)
    with pytest.raises(ValueError):
        n.eligible({'fit':[],'held':[]},{'fit':[],'held':[]})


def test_perceptual_residual_matches_lab_units_and_analytic_derivative():
    import cv2 as cv
    a=np.random.default_rng(7419).uniform(.023,.83,(22,3))
    lab,grad=n.perceptual(a)
    expected=cv.cvtColor(a[None].astype('f'),cv.COLOR_RGB2LAB)[0]
    assert np.max(abs(lab*100.-expected))<.34
    for direction in np.eye(3):
        h=1.e-6
        numerical=(n.perceptual(a+h*direction)[0]-n.perceptual(a-h*direction)[0])/(2*h)
        assert np.max(abs(numerical-grad@direction))<1.e-5


def test_perceptual_relighting_recovers_intensity_without_altering_hues():
    from scripts.irradiance import display
    rng=np.random.default_rng(881)
    base=rng.uniform(.067,.21,(15,21,3))
    field=rng.uniform(.008,.02,(*base.shape,7))
    true=np.asarray([-.15,-.27,.36,.18,.5,-.53,.09])
    truth=display(base+np.einsum('...n,n->...',field,true),.67,.05)[0]
    pred,row=n.invert(truth,base,field,np.ones(truth.shape[:2]),.67,.05,1.e-10,space='cie')
    assert row['space']=='cie'
    assert np.allclose(pred,true,atol=.00034)
