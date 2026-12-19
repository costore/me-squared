import numpy as np
import pytest
from scripts import epithelium as e


def sample_grid(side=1):
    t,v=np.meshgrid(np.linspace(0.,1.,24),np.linspace(-1.,1.,14),indexing='ij')
    x=(9.+5.3*t+.08*v)*side
    y=v*2.46-.133*t
    r=15.37-.071+t*1.69+1.33*t**2
    return np.stack([x,y,np.sqrt(r**2-x*x-y*y)],-1)


def test_anatomical_transition_preserves_edges_and_reduces_crossing_slope():
    for p in (sample_grid(1),sample_grid(-1)):
        q,v,d=e.film(p,np.zeros(3),15.37,e.OPT['choices'][2])
        assert q.shape==p.shape and v.shape==p.shape[:2]
        assert np.allclose(q[10:],p[10:]) and np.all(v[10:]==1.)
        assert np.all(v[0]==0.) and np.all(np.diff(v,axis=0)>=-1.e-6)
        assert d['slope']<d['previous'] and d['cosine']>.81
        assert d['safe'] and d['edge']['max_edge_mm']<-.038
        assert np.max(np.linalg.norm(q-p,axis=2))<.275


def test_transition_geometry_tracks_head_translation_and_rejects_a_distant_plica():
    p=sample_grid()
    offset=np.array([41.,32.,17.])
    z=np.zeros(3)
    a,m,_=e.film(p,z,15.37,e.OPT['choices'][1])
    b,n,_=e.film(p+offset,offset,15.37,e.OPT['choices'][1])
    assert np.allclose(a,b-offset) and np.allclose(m,n)
    with pytest.raises(ValueError):
        e.film(p+8.,z,15.37,e.OPT['choices'][1])


def test_physical_continuity_can_veto_lower_average_image_error():
    old=[dict(cost=.05,seam=.04,error=.041,gradient=.018)]*2
    new=[dict(cost=.047,seam=.033,error=.04,gradient=.016)]*2
    assert e.improves(old,new,True)
    assert not e.improves(old,new,False)
    assert not e.improves(old,new[:1]+[dict(new[1],seam=.046)],True)
