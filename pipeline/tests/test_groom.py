import importlib.util
import numpy as np


def test_hair_roots_follow_area_not_number_of_faces():
    assert importlib.util.find_spec('scripts.groom')
    from scripts.groom import scatter
    v=np.array([[0.,0,0],[2.,0,0],[0.,2,0],[8.,0.,0],[9.,0,0],[8.,1,0]])
    n=np.broadcast_to([0,0,1],v.shape)
    tri=np.arange(6).reshape(2,3)
    p,norm=scatter(v,n,tri,5000,np.random.default_rng(81))
    assert .77 < (p[:,0]<3).mean() < .83
    assert p[:,2].max()==0 and norm[:,2].min()>.999


def test_taper_and_root_contact():
    assert importlib.util.find_spec('scripts.groom')
    from scripts.groom import strands
    rng=np.random.default_rng(25)
    p=np.zeros((100,3));n=np.broadcast_to([0,0,1.],p.shape)
    path,r=strands(p,n,np.array([1.,0.,.6]),np.full(100,3.),.036,rng)
    assert np.all(path[:,0,2]<=0.) and np.all(path[:,-1,2]>.1)
    assert np.all(r[:,0]>r[:,-1])
    assert r.min()>0 and r.max()<.07
    assert (np.linalg.norm(path[:,-1],axis=1)>2.5).mean()>.9
