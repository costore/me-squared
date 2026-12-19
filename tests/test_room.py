import numpy as np


def test_latlong_uses_cycles_axes_and_wraps_the_longitude():
    from scripts.room import latlong
    dirs=np.array([[1,0,0],[0,-1,0],[0,1,0],[0,0,1],[0,0,-1]],float)
    assert np.allclose(latlong(dirs)[:3],[[.5,.5],[.75,.5],[.25,.5]])
    assert np.allclose(latlong(dirs)[3:,1],[0.,1.])
    assert np.allclose(latlong(dirs,np.pi/2)[:2],[[.25,.5],[.5,.5]])
    assert np.allclose(latlong(dirs)[1],latlong(dirs,-4*np.pi)[1])


def test_fit_recovers_yaw_from_glints_not_from_scleral_intensity():
    from scripts.room import align,lookup
    env=np.zeros((48,96),np.float32)
    env[15:32,68:73]=3.
    env[14:27,43:50]=1.85
    rng=np.random.default_rng(1)
    rays=rng.normal(size=(1645,3))
    rays/=np.linalg.norm(rays,axis=1,keepdims=True)
    goal=.89*lookup(env,rays,-np.pi/4,.0)
    fit=align(env,rays,goal,[0.],48)
    assert np.isclose(fit['yaw'],-np.pi/4,atol=.025)
    assert fit['score']>.96 and fit['gain']>0.


def test_absent_highlight_does_not_invent_a_high_confidence_orientation():
    from scripts.room import align
    fit=align(np.ones((20,40),np.float32),np.zeros((0,3)),np.zeros(0),[0.],16)
    assert fit['score']==0 and fit['yaw']==0 and fit['gain']==0


def test_registered_appearance_and_reflections_are_repeatable_stages():
    from scripts.pipeline import feedback_stages
    labels=[item.label for item in feedback_stages()]
    assert labels[labels.index('detail')+1]=='character'
