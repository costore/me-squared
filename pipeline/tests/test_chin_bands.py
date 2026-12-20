"""Fit only illuminated training pixels. Evaluate individual pale shafts without spilling onto skin."""
import numpy as np
import pytest
from scipy.sparse import csc_matrix
from scripts import chin_bands as b


def data():
    w=np.ones((45,53),'d')
    rng=np.random.default_rng(3)
    w[8:11,8:14]=0.
    w[:,41:]=0.
    ref=.32+rng.normal(0,.015,w.shape)
    M=np.zeros([*w.shape,4])
    for i in range(4):
        M[9:32,i*11+7,i]=.2
    M[:,8,:]+=.38*M[:,7,:]
    M[:,9,:]+=.16*M[:,7,:]
    goal=ref+M@np.array([.38,.88,1.61,.28])
    return ref,goal,w,csc_matrix(M.reshape(-1,4))


def test_band_fit_analytic_gradient_and_calibration_bound():
    a,g,w,M=data()
    controls=[2.1,1.2,2.9,.004]
    obj=b.energy(a,g,w,1.,controls)
    u=np.random.default_rng(3).normal(0.,.1,a.shape)
    f,d=obj(a)
    h=1.e-6
    assert np.sum(d*u)==pytest.approx((obj(a+h*u)[0]-obj(a-h*u)[0])/(2.*h),rel=1.e-5)
    x,stats=b.fit(M,a,g,w,1.,controls)
    assert stats['before']>stats['after']>0.
    assert .3<x[0]<.47 and .82<x[1]<.96
    assert x[2]==1. and 0.<=x[3]<=.34


def test_withheld_values_cannot_help_the_fit():
    a,g,w,M=data()
    controls=[1.6,.3,.1,.003]
    orig=b.fit(M,a,g,w,1.,controls)[0]
    g[w==0]=.96
    a[w==0]=.04
    after=b.fit(M,a,g,w,1.,controls)[0]
    assert np.allclose(orig,after,atol=1.e-9)
    with pytest.raises(ValueError):
        b.fit(M,a,g,w,1.,[1,1,1,-.3])


def test_initial_selection_uses_training_region_only():
    def row(total,pale,dark,shade,unseen):
        return dict(fit=dict(loss=total,pale=pale,dark=dark,shade=shade,texture=1.),held=dict(loss=unseen))
    entries=[row(1,1,1,1,.6),row(.67,.91,.97,.92,1.2),row(.75,.53,.94,1.10,.2),row(.84,.99,.99,.98,.1)]
    assert b.choose(entries)==1
    assert b.choose([entries[0],entries[2]])==0
