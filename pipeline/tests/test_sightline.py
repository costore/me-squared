import numpy as np
import pytest
from scripts import sightline as s


def frame():
    t=np.linspace(-np.pi,np.pi,128,endpoint=False)
    p=np.c_[27*np.cos(t)+34,24*np.sin(t)+25,112.-3*np.cos(t)]
    d=np.c_[np.cos(t),np.sin(t),np.zeros_like(t)]
    r=np.linspace(0,2*np.pi,20,endpoint=False)
    return p[:,None]+d[:,None]*.48*np.cos(r)[None,:,None]+np.array([0.,0.,.69])[None,None,:]*np.sin(r)[None,:,None]


def test_rear_roll_cannot_offset_the_fitted_image_or_the_front_highlights():
    eye=np.array([6.5,42.1,430.])
    p=frame()
    np.testing.assert_array_equal(s.setback(p,eye,[0.,0.]),p)
    q=s.setback(p,eye,[.815,.126])
    def project(x):
        return (x-eye)[...,:2]/(eye[2]-x[...,2:])
    np.testing.assert_allclose(project(q),project(p),atol=1.e-10)
    np.testing.assert_allclose(q[:,:11],p[:,:11])
    assert np.max(abs(q[:,-5,2]-p[:,-5,2]))>.8
    assert .1<np.min(abs(q[:,-5,2]-p[:,-5,2]))<.13
    proof=s.audit(p,q,eye)
    assert proof['safe'] and proof['pixel_shift']<.0001 and proof['front_mm']<.001
    for bad in [[.914,1.37],[-.61,.2],[np.nan,.3]]:
        with pytest.raises(ValueError):
            s.setback(p,eye,bad)


def test_local_fold_and_non_collinear_motion_are_rejected():
    p=frame()
    eye=np.array([6.5,42.1,430.])
    q=s.setback(p,eye,[.71,.11])
    q[:,12]=q[:,16]
    assert not s.audit(p,q,eye)['safe']
    q=s.setback(p,eye,[.71,.11])
    q[:,5,0]+=.022
    assert not s.audit(p,q,eye)['safe']


def test_shadow_scoring_rejects_bright_shoulders_and_motion():
    u=np.linspace(-1.,1.,35)
    ridge=np.exp(-.5*(u/.32)**2)
    ref=np.repeat((.72-.25*ridge)[None],29,axis=0)
    mid=np.repeat((.72-.176*ridge)[None],29,axis=0)
    old=np.repeat((.72-.12*ridge)[None],29,axis=0)
    control=s.trace_cost(ref,old,u)
    assert s.trace_cost(ref,mid,u)['cost']<control['cost']
    assert s.trace_cost(ref,ref,u)['cost']==0.
    assert s.trace_cost(ref,ref+.21,u)['cost']>control['cost']
    assert s.trace_cost(ref,np.roll(ref,9,axis=1),u)['cost']>control['cost']


def test_select_without_leaking_held_arcs_then_guard_integrity():
    def block(x,e=.11):
        return dict(cost=x,wire=e,contrast=[.15,.11],tone=.063,core=.03)
    rows=[dict(fit=block(.21),held=block(.22)),dict(fit=block(.196),held=block(.212)),
          dict(fit=block(.169,.23),held=block(.140))]
    assert s.select(rows)==1 and s.accept(rows[0],rows[1])
    rows[1]['held']['wire']*=1.1
    assert s.select(rows)==1 and not s.accept(rows[0],rows[1])
    rows[1]['held']=block(.215)
    rows[1]['held']['contrast'][1]+=.025
    assert not s.accept(rows[0],rows[1])
