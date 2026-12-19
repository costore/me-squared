import numpy as np


def test_panel_normal_directions_cover_inferred_glints():
    from scripts.glints import cluster
    y,x=np.mgrid[-.3:.3:31j,-.52:.52:52j]
    coords=np.zeros((*x.shape,10),'f')
    coords[:,:,0]=(x<0).astype(float)
    coords[:,:,3:6]=[0.,-.091,.035]
    coords[:,:,6:9]=np.dstack([x,-np.ones_like(y),y])
    coords[:,:,6:9]/=np.linalg.norm(coords[:,:,6:9],axis=-1,keepdims=True)
    h=np.exp(-((x-.27)/.057)**2-((y-.12)/.046)**2)
    k=np.exp(-((x+.18)/.046)**2-((y+.04)/.049)**2)
    candidates=cluster(coords.reshape(-1,10),(.012+h+k).ravel(),2,.604,.15)
    where=np.stack([v['axis'] for v in candidates])
    assert len(where)==2 and np.max(abs(where[:,1]+1.))<.075
    projected=where[:,[0,2]]/-where[:,1,None]
    for point in ([.27,.12],[-.18,-.04]):
        assert np.min(np.linalg.norm(projected-point,axis=1))<.045


def test_cornea_stats_improve_with_gain_without_changing_eye_geometry():
    from scripts.glints import gain
    assert gain(38.,27.,.7,1.7)>1.1
    assert gain(16.,20.,.72,1.8)<1.
    assert gain(88.,0.,.7,1.6)==1.6
    assert abs(gain(23.,23.,.8,1.7)-1.)<.001


def test_ambiguous_or_empty_reflections_create_no_panel():
    from scripts.glints import cluster
    assert not cluster(np.empty((0,10),'f'),np.empty(0),4,.6,.21)
    assert not cluster(np.ones((20,10),'f'),np.zeros(20),4,.6,.21)
