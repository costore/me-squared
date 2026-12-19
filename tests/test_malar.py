import numpy as np
import pytest
from scripts import malar


def record(side):
    y=np.arange(875.,1224.)
    t=(y-y[0])/348
    err=-4.15*np.cos(5.*t)*(1.+.18*side)
    shift=err*np.clip(np.minimum(t,1.-t)/.079,0.,1.)
    return dict(y=y,confidence=np.ones_like(t),goal=err,start=np.zeros_like(t),offset=shift,side=side)


def test_malar_transition_preserves_measured_asymmetry_and_skips_held_pixels():
    m=record(1)
    a=malar.fit(m,1.)
    for i in ['slope','acceleration']:
        assert a['new'][i]<a['old'][i]*.84
    assert np.count_nonzero(a['field'][:33])>3
    assert a['field'][0]==0
    assert abs(a['field'][-1])<1.e-6
    y=np.array(a['y'])
    np.testing.assert_allclose(a['field'][y>=1000],m['offset'][m['y']>=1000])
    b=malar.fit(record(-1),1.)
    assert not np.allclose(b['field'],a['field'])
    m['goal'][malar.split(len(m['goal']),1.)]+=25.
    np.testing.assert_array_equal(malar.fit(m,1.)['field'],a['field'])


def test_edits_stay_out_of_globe_ear_cranium_lip_and_jaw():
    class Camera:
        f=1850.
        r=np.eye(3)
        def depth(self,p):
            return np.full(len(p),400.)
        def project(self,p):
            return np.column_stack((p[:,0],945-p[:,1]*4.8))
    points=np.float64([[70,15,46],[70,-15,45],[36,11,78],[73,29,41],[70,15,0],[70,11,94],
                       [71,-82,32],[-70,15,46]])
    motion=malar.correct(points,Camera(),[malar.fit(record(s),1.) for s in [-1,1]])
    assert np.allclose(motion[:,1:],0)
    assert np.allclose(motion[1:7],0)
    assert motion[0,0]<-.08 and motion[-1,0]>.08


def test_approve_demands_frontal_fidelity_and_an_independent_lambert_improvement():
    values=dict(normal=.012,shade=.003,total=.022,correspondence=1.17)
    before=dict(normal=.151,shade=.071,total=.168,correspondence=1.08)
    assert malar.relieved(before,values)
    for k,v in [('shade',.072),('normal',.124),('correspondence',2.6),('total',.197)]:
        assert not malar.relieved(before,dict(values,**{k:v}))


def test_diagnostic_accounts_for_ridge_moving_up_or_down_profile():
    plane=np.zeros((1280,1024,3),'f')
    y=np.arange(1280)[:,None]
    clean=plane.copy()
    clean[:,:,2]=.08+.0003*(y-608)
    trough=clean.copy()
    trough[:,:,2]-=.19*np.exp(-.5*((y-694)/11.)**2)
    old=malar.residual(clean,trough,'left90')
    assert old['center']>.166 and old['peak']>.172
    shifted=clean.copy()
    shifted[:,:,2]-=.19*np.exp(-.5*((y-659)/11.)**2)
    new=malar.residual(clean,shifted,'left90')
    assert new['peak']>.95*old['peak'] and new['center']<old['center']
    assert malar.residual(clean,clean,'right90')['peak']<1.e-9
