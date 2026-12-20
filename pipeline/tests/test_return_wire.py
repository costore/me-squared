"""Physical and statistical requirements for the metal arm fit."""
import numpy as np
import pytest
from scripts import return_wire as w


def test_support_is_smooth_and_anchors_are_fixed():
    control=np.array([[.18,.4],[-.3,.15],[.14,-.24]])
    part=w.field(control,98)
    assert part['Pad arm'].shape==(98*20,2)
    assert part['Pad socket'].shape==(392,2)
    assert part['Pad screw'].shape==(336,2)
    assert np.max(abs(part['Pad arm'][:20*12]))==0
    assert np.max(abs(part['Pad socket'][:56]))==0
    for p in part.values():
        assert np.allclose(p[-1],control[-1])
        assert np.max(np.linalg.norm(np.diff(p,axis=0),axis=1)) < .15
    assert np.allclose(part['Pad arm'].reshape(98,20,2).std(1),0)


@pytest.mark.parametrize('bad',[np.nan,.93,np.inf])
def test_guard(bad):
    with pytest.raises(ValueError):
        w.field(np.full((3,2),bad),94)


def test_recover_joint_response_without_tuning_against_validation_pixels():
    rng=np.random.default_rng(973)
    H,W=36,87
    yy,xx=np.mgrid[:H,:W]
    mask=[xx<41,xx>45]
    z=rng.uniform(.15,.64,(H,W))
    held=(xx+3*yy)%4==1
    ctx=dict(unit=1.,held=held,sides=[{'combined':q.astype(float)} for q in mask])
    j=rng.normal(size=(6,H,W))*.085
    goal=rng.uniform(-.126,.09,(2,3,2))
    ctx['gray']=z+sum((v.ravel()@j.reshape(6,-1)).reshape(H,W)*m for v,m in zip(goal,mask))
    probe=w.steps()
    assert probe.shape==(8,6)
    assert np.max(abs(probe.T@probe-np.eye(6)*8*w.OPT['step_mm']**2))<1.e-14
    shots=z+np.tensordot(probe,j,axes=1)
    x=w.estimate(ctx,z,shots)
    assert x.shape==(2,3,2)
    assert np.max(abs(x-goal))<.006
    ctx['gray'][held]=50.
    np.testing.assert_allclose(w.estimate(ctx,z,shots),x,atol=1.e-9)
    with pytest.raises(ValueError):
        w.estimate(ctx,z,shots[:-1])


def test_unsafe_improvement_is_excluded_from_trial():
    data=[{'cost':k,'head':k,'stem':k,'sides':[k,k]} for k in (.1,.08,.03)]
    rows=[{'fit':r,'held':r} for r in data]
    assert w.select(rows,[True,True,False])==1
    assert w.select(rows,[True,False,False])==0
    with pytest.raises(ValueError):
        w.select(rows,[False,True,True])
