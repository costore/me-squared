import numpy as np


def test_lashes_follow_lid_and_emerge_with_taper_in_a_slope():
    from scripts.lash_fit import shape,check
    x=np.linspace(-41,-19,84)
    p=np.zeros((len(x),7,3),np.float32)
    p[:,:,0]=x[:,None]
    p[:,:,1]=31.
    p[:,:,2]=91.
    r=np.full((len(x),7),.032,np.float32)
    def depth(q):
        return 92.13-.9*(q[...,1]-31.)+.09*(q[...,0]+30.)
    out,radius=shape(p,r,False,depth,np.random.default_rng(745),1.)
    metrics=check(out,depth)
    assert metrics['exposed_tips']>.985
    assert metrics['buried_roots']==1.
    assert out.shape==(84,13,3)
    assert (radius[:,-1]<radius[:,0]*.085).all()
    assert np.all((out[:,-1,1]-out[:,0,1])<0)
    assert np.ptp(out[:,-1,0]-out[:,0,0])>.6
    assert np.max(np.linalg.norm(np.diff(out,axis=1),axis=2))<1.4


def test_upper_lashes_curve_up_and_do_not_cross_into_skin():
    from scripts.lash_fit import shape,check
    p=np.zeros((160,7,3),np.float32)
    r=np.full(p.shape[:2],.032,np.float32)
    p[:,:,0]=np.linspace(19,42,len(p))[:,None]
    p[:,:,1]=36.
    p[:,:,2]=92.
    def depth(q):
        return 93.2+.6*(q[...,1]-36.)-.05*(q[...,0]-30.)
    out,radius=shape(p,r,True,depth,np.random.default_rng(445),1.)
    metrics=check(out,depth)
    assert metrics['exposed_tips']>.99 and metrics['buried_roots']==1
    assert np.median(out[:,-1,1]-out[:,-3,1])>.04
    assert np.median(out[:,2,1]-out[:,0,1])<0
    assert np.max(np.linalg.norm(out[:,-1]-out[:,0],axis=1))<7.
