import numpy as np


def test_meniscus_edges_taper_at_both_corners():
    from scripts.eyelid import meniscus
    vertices=np.zeros((4000,3))
    xx=np.linspace(0.,1.,17)
    vertices[1507:1524]=np.c_[-44.+26*xx,32.-1.7*np.sin(np.pi*xx),86.+8.*np.sin(np.pi*xx)]
    v,q=meniscus(vertices,'R',.206)
    assert q.ndim==2 and q.shape[1]==4 and len(q)>230
    assert np.all(q>=0) and q.max()<len(v)
    a,b,c,d=v[q].transpose((1,0,2))
    area=np.linalg.norm(np.cross(c-a,d-b),axis=1)
    assert np.all(area>1.e-6)
    assert np.isfinite(v).all()
    assert v[:,0].min()>-44. and v[:,0].max()<-18.
    assert v[:,1].min()>=29.8 and v[:,1].min()<30.36
    assert v[:,2].max()<94.5


def test_lash_elasticity_keeps_follicles_fixed_and_adds_tip_variation():
    from scripts.eyelid import sweep
    t=np.linspace(0.,1.,9)
    xyz=np.zeros((28,9,3),'f')
    xyz[:,:,0]=np.linspace(-43.,-20.,28)[:,None]-.34*t
    xyz[:,:,1]=33.-.8*t-2*t*(1.-t)
    xyz[:,:,2]=89.+4*t
    r=np.full(xyz.shape[:2],.024,'f')
    new,gauge=sweep(xyz,r,np.random.default_rng(5),dict(max_strand_mm=6.65))
    np.testing.assert_allclose(xyz[:,0],new[:,0])
    assert np.std(new[:,-1,1])>.13 and (gauge>0).all()
    assert np.max(np.linalg.norm(new[:,-1]-new[:,0],axis=1))<6.68
