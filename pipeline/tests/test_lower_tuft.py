"""Optical density of sparse hairs directly beneath the lower lip."""
import numpy as np
import pytest
from scripts import lower_tuft as t


def samples():
    y=np.array([4.,13.,18.,29.,37.,55.,79.,34.,35.])
    xy=np.zeros((len(y),7,2),dtype='f')
    xy[:,:,1]=y[:,None]+np.linspace(0.,12.,7)
    xy[-1,:,0]=-128.
    r=np.array([.036]*5+[.054,.056,.059,.041],dtype='f')[:,None]*np.linspace(1.,.24,7,dtype='f')
    p=np.zeros((*r.shape,3),'f')
    p[:,:,1]=-45-np.linspace(0.,1.4,7)
    p[:,:,2]=111+np.linspace(0.,.42,7)
    p[7,:,2]=-50.
    p[:,:,0]=np.arange(len(p))[:,None]
    return p,r,xy


def test_cut_preserves_unrelated_hair_attachment_and_root_order():
    p,r,xy=samples()
    for i,opt in enumerate(t.OPT['profiles']):
        q,s,m=t.cut(p,r,xy,opt)
        assert np.array_equal(q[:,0],p[:,0]) and np.all(s>0) and (s<=r).all()
        assert np.array_equal(q[[0,6,7,8]],p[[0,6,7,8]]) and np.array_equal(s[[0,6,7,8]],r[[0,6,7,8]])
        assert np.all(np.diff(q[:,:,1],axis=1)<0)
        assert np.all(s[xy[:,:,1]<18]==r[xy[:,:,1]<18])
        if i==0:
            assert not m.any() and np.array_equal(q,p) and np.array_equal(s,r)
        else:
            assert m[4] and np.any(s[4]<r[4])
    for bad in ([-1.,.08,0,0],[0.,.95,.75,.25],[0.,0.,np.nan,.5],[0.]):
        with pytest.raises(ValueError):
            t.cut(p,r,xy,bad)


def test_fit_cannot_peek_into_reserved_columns():
    y,x=np.mgrid[-30:180,-145:145]
    xy=np.stack([x,y],2)
    rng=np.random.default_rng(20)
    goal=rng.random((*x.shape,3))*.1+.24
    image=np.clip(goal+rng.normal(0.,.025,goal.shape),.1,.9)
    split=t.split(xy)
    a=t.measure(goal,image,xy,1.)
    corrupt=image.copy()
    corrupt[split]*=.34
    b=t.measure(goal,corrupt,xy,1.)
    assert a['fit']==b['fit'] and b['held']['loss']>a['held']['loss']
    assert t.measure(goal,goal,xy,1.)['fit']['loss']==pytest.approx(0.,abs=1.e-7)
    with pytest.raises(ValueError):
        t.measure(goal,image*np.nan,xy,1.)


def test_select_only_with_two_fitted_resolutions_and_retest_afterwards():
    base=dict(loss=1.,frequency=1.,mae=1.,color=1.,edge=1.,direction=1.)
    def row(g,h):
        return dict(fit=dict(base,loss=g,frequency=g),held=dict(base,loss=h,frequency=h))
    a=row(1.,1.)
    c=row(.81,1.30)
    d=row(.94,.94)
    assert t.elect([a,c,d],[a,c,d])==1 and not t.passed(a,c)
    assert t.passed(a,d)
    assert t.elect([a,d],[a,row(1.04,.87)])==0
    assert not t.passed(a,dict(d,fit=dict(d['fit'],edge=1.34)))
    with pytest.raises(ValueError):
        t.elect([a,d],[a])


def test_saved_selection_requires_both_fresh_paired_exposures():
    base=dict(loss=1.,frequency=1.,mae=1.,color=1.,edge=1.,direction=1.)
    good=dict(base,loss=.78,frequency=.76)
    a=dict(fit=base,held=base)
    b=dict(fit=good,held=good)
    c=dict(fit=dict(base,loss=.93),held=good)
    records=dict(screen=[a,b,c],print_screen=[a,b,c],verification=[a,b],large=[a,b])
    assert t.verdict(records)==(1,True)
    records['large']=[a,dict(b,held=base)]
    assert t.verdict(records)==(1,False)
    records['large']=[a,b,c]
    with pytest.raises(ValueError):
        t.verdict(records)
    del records['large']
    with pytest.raises(ValueError):
        t.verdict(records)


def test_region_boundaries_leave_lip_body_and_chin_outside():
    pts=np.array([[0,7],[10,19],[0,38],[0,54],[0,73],[83,38],[0,130]],float)
    support=t.envelope(pts,'core')
    assert np.array_equal(support[[0,1,4,5,6]],np.zeros(5)) and support[2]==1 and 0.<support[3]<1.


def test_blender_hand_off_compares_both_positions_taper_and_surface_record(tmp_path):
    profile=dict(file='curves/1',sha='profile')
    color={'albedo':{'sha':'first'}}
    record=dict(qualified=True,source='old',control=dict(groom=profile,channels=color))
    spec=dict(groom=profile,channels=color,decision='good')
    assert t.matches(record,spec,'old','good')
    assert not t.matches(record,spec,'another','good')
    assert not t.matches(record,dict(spec,channels={}), 'old','good')
    assert not t.matches(record,dict(spec,groom={'sha':'other'}),'old','good')
    assert not t.matches(record,spec,'old','bad')
