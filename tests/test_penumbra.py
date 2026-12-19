"""Scale smooth and sharp Cycles responses with withheld blocks."""
import numpy as np


def test_lamps_keep_recovered_positions_and_guard_total_offset():
    from scripts.penumbra import sample_layout
    cfg=dict(radius=.84,energy=7.,ambient=.31,angles=[[10,55,.51],[-10,55,.51]])
    lights=[dict(position=[.15,-.67,.19],diameter=.22,energy=4.,target=[0.,-.07,.004],
                 color=[.97,.76,.52]),dict(position=None,color=[1.,1.,1.],energy=.164)]
    lamps,prior=sample_layout(lights,cfg)
    assert len(lamps)==4
    assert np.allclose(prior[0],np.array([.97,.76,.52])*4/7)
    assert np.allclose(prior[-1],.164/.31)
    assert np.all(prior[1:-1]==0.)
    assert lamps[0]['position']==lights[0]['position']
    assert lamps[1]['position'][0]>0. and lamps[2]['position'][0]<0.


def test_fit_fixed_specular_term_and_penumbra_separately():
    from scripts.penumbra import solve
    from scripts.regions import srgb
    y,x=np.mgrid[:104,:164].astype('f')
    # A local shadow and its displaced counterpart.
    v1=.125-.07*np.exp(-((x-64-.09*y)/2.)**2)+.01*x/140
    v2=.115-.06*np.exp(-((x-75-.09*y)/6.)**2)-.014*y/121
    amb=.04+.02*x/181
    linear=np.stack([v1,v2,amb],axis=-1)
    fixed=(.014+.006*np.sin(y/9.))[...,None]*np.ones(3,'f')
    rgb=np.repeat(linear[:,:,None,:],3,axis=2)
    gains=np.array([[.92,.83,.79],[.15,.24,.43],[.41,.25,.34]])
    observation=srgb(fixed+np.einsum('hwci,ic->hwc',rgb,gains))**(1/.74)
    prior=np.array([[.2]*3,[.83]*3,[.45]*3])
    opt=dict(scales=[.81,3.4,9.4],contrast_gain=[1.15,.43],budget=7500,
             penalty=.0000001,gamma=[.74],color_penalty=.0000001)
    fit=solve(rgb,fixed,observation,np.ones_like(x),np.ones_like(x),prior,0.,opt)
    assert fit['best']['error']<fit['baseline']['error']*.1
    assert fit['best']['contrast']<fit['baseline']['contrast']*.1
    assert fit['best']['validation']>1200
    assert abs(fit['best']['gains'][0][0]-.92)<.05
    assert np.min(fit['best']['gains'])>=0.
