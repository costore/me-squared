import numpy as np


def test_valid_angular_returns_keep_only_visible_iris_rays():
    from scripts.corneal import measured
    data=np.zeros((31,62,3),'f')
    norm=np.zeros((31,62),'f')
    data[12:18,9:14]=np.array([1.,-1.,.2])/np.sqrt(2.04)
    norm[12:18,9:14]=1.
    data[12,9]=0.
    data[12,10]=[0.,.8,-.6]
    eyes=[dict(observed=[11.,15.,6]),dict(observed=[53.,15.,6])]
    row=measured(data,norm,eyes)
    assert row.shape==(28,10)
    assert np.all(row[:,0]==0) and np.allclose(np.linalg.norm(row[:,6:9],axis=1),1.)
    assert (row[:,9]>.7).all()


def test_angle_selection_limits_radiance_and_is_directional():
    from scripts.corneal import turn
    env=np.zeros((64,128),'f')
    env[5:24,7:25]=5.4
    rng=np.random.default_rng(201)
    dirs=rng.normal(size=(1440,3))
    dirs/=np.linalg.norm(dirs,axis=1,keepdims=True)
    from scripts.room import lookup
    truth=lookup(env,dirs,-np.pi/4,0.)*.6
    settings=dict(pitch_deg=[0.],yaw_steps=48,strength_limits=[.2,1.5],target_strength=1.)
    row=turn(env,dirs,truth,settings)
    assert np.isclose(row['yaw'],-np.pi/4,atol=.03) and .5<row['strength']<.68
    assert row['error']<.04
