import copy
import numpy as np
import pytest
from scripts import close_proof as p


def test_minimum_evidence_and_each_feature_checked():
    run=lambda bias:dict(observed=[dict(index=i,sface=.88+bias,landmarks=2.-bias) for i in range(17)])
    crops={k:dict(before=12.,after=12.09,mae=.5) for k in ('left','right','whole')}
    r=p.budget(run(0),run(-.0001),crops)
    assert r['accepted'] and r['pairs']==17 and r['change']==pytest.approx(-.0001)
    assert not p.budget(run(0),run(-.025),crops)['accepted']
    with pytest.raises(ValueError):
        p.budget(run(0),dict(observed=run(0)['observed'][:7]),crops)
    wrong=copy.deepcopy(crops)
    wrong['left']['after']+=.6
    assert not p.budget(run(0),run(.001),wrong)['accepted']
    wrong['right']['before']=float('nan')
    with pytest.raises(ValueError):
        p.budget(run(0),run(.002),wrong)


def test_identity_preserves_perturbations():
    points=[dict(index=i,sface=.91-.002*i,landmarks=1+.01*i) for i in range(17)]
    crops={k:dict(before=13.,after=13.,mae=.1) for k in ('left','right','whole')}
    r=p.budget(dict(observed=points),dict(observed=points[::-1][2:]),crops)
    assert r['pairs']==15 and r['change']==0. and r['shift']==0.
    with pytest.raises(ValueError):
        p.budget(dict(observed=points+[points[0]]),dict(observed=points),crops)


def test_compare_native_bounds():
    fake=np.linspace(0,4,144,dtype='f').reshape(8,6,3)
    actual=fake.copy()
    actual[:2]=0.
    m=p.deviations(fake,fake,actual,dict(top=(0,0,6,2),bottom=(0,4,6,8)))
    assert m['top']['after']>m['whole']['after']>m['bottom']['after']==0.
    with pytest.raises(ValueError):
        p.deviations(fake,fake,actual,dict(top=(-1,2,1,4)))
    with pytest.raises(ValueError):
        p.deviations(fake,fake,actual[1:],{})


def test_clearance_both_rounds():
    decision=dict(choices=['label'])
    pilot=dict(accepted=['second','label','other'],
          trials={k:dict(tests=dict(approved=True),exposure=dict(source=k)) for k in ('second','label','other')})
    held=dict(accepted=['label'],trials=dict(label=pilot['trials']['label']))
    assert p.clearance(decision,pilot,held)==('label','label')
    prior=copy.deepcopy(pilot)
    prior['trials']['label']['exposure']['source']='tampered'
    with pytest.raises(ValueError):
        p.clearance(decision,prior,held)
    with pytest.raises(ValueError):
        p.clearance(dict(choices=['second']),pilot,held)
    with pytest.raises(ValueError):
        p.clearance(dict(choices=[]),pilot,dict(accepted=[],trials={}))


def test_front_sampling_protects_camera_geometry():
    rgb=np.arange(600*800*3,dtype=np.uint16).reshape(800,600,3)
    straight=p.crop_front(rgb,[7,4,25,26],(600,800))
    assert np.array_equal(straight,rgb[4:26,7:25])
    copy=np.repeat(np.repeat(rgb,2,0),2,1)
    assert np.array_equal(p.crop_front(copy,[7,4,25,26],(600,800)),straight)
    with pytest.raises(ValueError):
        p.crop_front(copy[:799],[7,4,25,26],(600,800))
    with pytest.raises(ValueError):
        p.crop_front(copy.astype('u1'),[7,4,25,26],(600,800))
    with pytest.raises(ValueError):
        p.crop_front(copy,[7,-4,25,26],(600,800))
