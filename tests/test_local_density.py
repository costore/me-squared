import numpy as np


def test_local_secant_only_accepts_predictive_groom_changes():
    from scripts.local_density import strength
    a=np.full((50,132),.59,'f')
    b=a.copy()
    b[:,:84]-=.11
    y=a.copy()
    y[:,:32]-=.098
    y[:,40:84]+=.083
    s=strength(a,b,y,2.3)
    assert s[:,12].mean()>.77 and s[:,63].mean()<.03
    assert s[:,112].mean()<.05 and np.isfinite(s).all()


def test_sparse_groom_interpolation_keeps_roots_and_does_not_duplicate_originals():
    from scripts.local_density import combine
    n=15
    a=np.ones((n,8,3),'f')
    b=np.ones((n+3,8,3),'f')
    b[n:,:,0]=np.arange(3)[:,None]+3
    b[:,-1,2]+=2.
    r=np.ones(a.shape[:2],'f')*.026
    r1=np.ones(b.shape[:2],'f')*.039
    s=np.r_[np.linspace(0.,1.,n),[1.,0.,.53]]
    out,radius=combine(a,r,b,r1,s)
    assert np.array_equal(out[:n,0],a[:,0])
    assert len(out)==n+2 and np.all(radius>0)
    assert np.isclose(out[n//2,-1,2],2.)
    assert np.isclose(radius[0,0],.026) and np.isclose(radius[n-1,0],.039)
