import numpy as np
from scripts import cheek_silhouette as c


def test_silhouette_does_not_use_whisker_length_as_the_skin_edge():
    y,d=np.mgrid[:156,-24:25]
    edge=.019*(y-69)
    t=1./(1.+np.exp((d-edge)/1.17))
    rgb=np.array([.55,.53,.51])+t[...,None]*[.28,.078,-.043]
    rgb*=np.where(((y-d)%7==0)&(d>=0)&(d<11),.49,1.)[...,None]
    shift,w=c.observe(rgb,d[0])
    assert np.median(abs(shift-edge[:,0]))<.27
    assert np.median(w)>.48
    _,w=c.observe(np.ones_like(rgb)*.64,d[0])
    assert np.max(w)<.01


def test_periodic_holdout_cannot_pull_cheek_width():
    y=np.arange(320)
    offset=1.82*np.sin(y/78.)+.15*np.cos(y/7.)
    hold=y%39<10
    a=c.curve(offset,np.ones(320),hold)
    assert np.mean(abs(a[25:-25]-offset[25:-25]))<.19
    offset[hold]=4.81
    np.testing.assert_allclose(c.curve(offset,np.ones(320),hold),a)
    assert a[[0,-1]].max()<1.e-4


def test_surface_motion_avoids_anterior_features_and_tapers_on_back():
    x=np.array([[71.,-4.,53.],[71.,-3.,-36.],[12.,-4.,106.],[-74.,-9.,47.]])
    from scripts.camera import Camera
    cam=Camera(1280,1707,[0.,0.,0.,6.,-19.,427.,1859.])
    data=[dict(side=s,y=np.arange(879.,1240.),offset=np.ones(361)*v) for s,v in [(-1,.42),(1,-2.3)]]
    q=c.delta(x,cam,data)
    assert -.51<q[0,0]<-.31 and -.1<q[3,0]<-.057
    np.testing.assert_allclose(q[1:3],0.,atol=1.e-7)
    assert np.max(np.linalg.norm(q[:,1:],axis=1))<.012


def test_both_sides_need_independent_evidence_without_reflecting_one_side():
    u=np.linspace(0.,1.,211)
    q=dict(held=[3.2,1.25],fit=[2.9,1.13],confidence=np.ones(len(u))*.8,
        y=np.arange(len(u)),offset=2.81*np.sin(u*5.))
    g=dict(q,side=-1)
    v=dict(q,side=1,offset=-1.94*np.sin(u*4.8))
    assert c.qualified([g,v])
    assert not c.qualified([g,dict(v,held=[3.,3.1])])
    assert not c.qualified([g,dict(v,confidence=np.zeros(len(u)))])
    assert not c.qualified([g,g])
