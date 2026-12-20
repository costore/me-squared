import numpy as np
from scripts.helix import rays, edge, trace, profile_score, field, displacement


def test_last_outgoing_boundary_and_empty_support():
    signal=np.array([[1.,.7,.2,.82,.72,.36,0.],[.09,.12,.13,.1,.11,.0,.0]])
    dist,confidence=edge(signal,np.arange(7.),.50)
    assert abs(dist[0]-4.6111)<.01
    assert confidence[0]>0 and confidence[1]==0


def test_rays_find_the_tinted_ear_edge_despite_a_clipped_frame():
    record=rays(np.array([80.,60.]),1,1.,53)
    center=record['center']
    y,x=np.mgrid[:144,:154]
    r=np.hypot(x-center[0],y-center[1])
    im=np.full((*r.shape,3),.55,'f')
    im[r<22.]=[.7,.5,.321]
    im[y<55]=.1
    r,c,*_=trace(im,record)
    assert (c>.3).sum()>25
    assert np.median(abs(r[c>.3]-22.))<1.2


def test_moving_skin_follows_the_cranium_at_the_root_and_locks_earpieces():
    sites=np.array([[81.,13.,-3.],[81.,14.,-5.],[57.,13.,-3.],[81.,13.,75.]])
    distance=np.array([1.,12.,15.,16.])
    H=field(sites,distance,1)
    p=np.ones(H.shape[1])
    delta=displacement(H,p,1)
    assert np.linalg.norm(delta[1])>.78
    assert np.max(abs(delta[[0,2,3]]))<1.e-8


def test_profile_holdout_is_unbiased_by_unused_sites():
    current=np.array([3.,4.,5.,9.])
    target=np.array([4.,4.,120.,4.])
    out=profile_score(current,target,np.array([1.,1.,0.,1.]),np.array([True,True,True,False]))
    assert out['hold_mae_px']==.5
    assert out['fit_mae_px']==5.
