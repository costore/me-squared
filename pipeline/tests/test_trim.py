import numpy as np


def test_distance_to_annotated_edge_or_segmentation_with_consistent_polarity():
    from scripts.temples import signed
    region=np.zeros((60,90),'f')
    region[9:33,20:73]=1.
    line=[[20,25],[44,34],[73,25]]
    d=signed(region,line)
    assert d[26,44]>6 and d[40,44]<-5
    assert signed(region,[])[28,43]>3 and signed(region,[])[36,43]<-3
    assert np.isfinite(signed(region,[])).all()


def test_density_recovers_missing_soft_transition_without_cloning_dense_hair():
    from scripts.temples import transition
    x=np.array([-31.,-1.,3.,9.,9.,42.,56.])
    e=np.array([.3,.12,.13,.1,-.23,.19,.26])
    p=transition(x,e,np.ones_like(x))
    assert p[0]==0. and p[-1]==0. and p[2]>p[1]
    assert p[3]>p[4]*3. and 0.<=np.min(p) and np.max(p)<=1.


def test_direction_correction_does_not_push_cut_shaft_under_skin():
    from scripts.temples import guard
    roots=np.array([[1.,3.,5.],[2.,6.,9.],[3.,3.,1.]])
    n=np.tile([0.,0.,1.],(len(roots),1))
    direction=np.array([[0,1.,-.4],[0.,.2,.9],[1.,0.,.3]])
    d=guard(direction,n,.27)
    assert np.allclose(np.linalg.norm(d,axis=1),1.)
    assert np.all(d[:,2]>=.27-1e-5)
    assert np.isclose(d[1,1]/d[1,2],.2/.9)
