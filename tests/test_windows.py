import numpy as np
from scipy import sparse


def test_width_derivative_separates_endpoints_and_conserves_silhouette_area():
    from scripts.windows import response
    v=np.c_[(np.arange(11)+19.5),np.full(11,21.)][None]
    a=response(v,np.full((1,11),.4),np.ones((1,11)),(61,61),1).toarray().reshape(61,61,2)
    assert np.allclose(a.sum(),4.,rtol=.005)
    assert np.allclose(a.sum((0,1)),[2.,2.],rtol=.005)
    assert a[:,19,1].sum()<.13*a[:,19,0].sum()
    assert a[:,30,0].sum()<.13*a[:,30,1].sum()


def test_occlusion_makes_unseen_curves_inert():
    from scripts.windows import response
    v=np.repeat(np.c_[(np.arange(11)+8.),np.full(11,23.)][None],2,axis=0)
    known=np.ones((2,11))
    known[0]=0.
    a=response(v,known+.33,known,(52,51),2)
    assert a.shape==(26*26,4)
    assert abs(a[:,[0,2]].sum())<1.e-7 and a[:,[1,3]].sum()>0.


def test_darker_source_requires_increased_absorption():
    from scripts.windows import target
    img=np.full((128,128),.3,'f')
    goal=img.copy()
    goal[42:80,54]=.16
    goal[42:80,69]=.48
    d=target(img,goal,1.,.25)
    assert d[55,54]>.3 and d[55,69]<-.25
    assert abs(d[1,0])<.002


def test_shapes_stay_positive_and_understood_away_from_view():
    from scripts.windows import gauge
    r=np.linspace(.032,.003,11)[None].repeat(3,axis=0)
    x=gauge(r,np.array([1.,.29,1.31,1.,1.2,.31]),np.array([1.,1.,0.]),.052)
    assert np.allclose(x[[0,2]],r[[0,2]])
    assert (x>0).all() and x[1,0]<r[1,0] and x[1,-1]>r[1,-1]
