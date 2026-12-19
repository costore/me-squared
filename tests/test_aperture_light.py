import numpy as np


def test_sparse_angular_support_fits_slats_without_replaying_pixels():
    from scripts.aperture_light import propose
    x,y=np.mgrid[-.48:.48:39j,-.3:.3:27j]
    ray=np.c_[x.ravel(),-np.ones(x.size),y.ravel()]
    ray/=np.linalg.norm(ray,axis=1,keepdims=True)
    goal=(np.exp(-((x-.174)/.043)**2-(y/.14)**4)+.32*np.exp(-((x+.14)/.066)**2-(y/.2)**2)).ravel()
    options=dict(radius=.76,count=3,roll_deg=[-17,0,23],sizes=[[.049,.2],[.078,.32]],min_support=6)
    panels=propose(ray,goal,options)
    assert 1<=len(panels)<=3
    assert abs(panels[0]['position'][0]/.76-.174)<.06
    assert panels[0]['height']>panels[0]['width']
    assert propose(ray,np.zeros_like(goal),options)==[]


def test_transfer_holds_out_entire_regions_and_rejects_unhelpful_directions():
    from scripts.aperture_light import measure
    rng=np.random.default_rng(199)
    light=rng.uniform(.002,.04,(438,4))
    truth=np.array([.9,.26,0.,.5])
    base=np.full(len(light),.006)
    test=np.arange(len(base))%4==0
    opt=dict(fit_tolerance=.001,upper=1.41,regularization=.002)
    x,diagnostic=measure(base,light,base+light@truth,test,opt)
    np.testing.assert_allclose(truth,x,atol=.056)
    assert diagnostic['heldout'][1]<diagnostic['heldout'][0]*.1
    assert all(q>=0. for q in x)


def test_return_fit_attenuates_globe_spill_under_a_sclera_budget():
    from scripts.aperture_light import guarded
    base=np.ones(500)*.014
    lights=np.zeros((500,2))
    lights[:150,0]=lights[150:300,1]=.057
    lights[300:,0]=.133
    sclera=np.arange(500)>=300
    desired=base+np.where(sclera,0.,.05)
    holdout=(np.arange(len(base))%5)==0
    x,record=guarded(base,lights,desired,sclera,holdout,dict(upper=1.7,regularization=.026,
                   fit_tolerance=.0001,spill_weight=1.2))
    assert record['transferable'] and x[0]<.18 and x[1]>.69
