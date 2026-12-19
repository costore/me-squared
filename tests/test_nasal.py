import numpy as np


def test_light_asymmetric_tissue_smoothing_fixed_boundary():
    from scripts.nasal import fair_patch
    y,x=np.mgrid[-7:8,-7:8]
    grid=np.arange(225).reshape(x.shape)
    v=np.c_[x.ravel(),y.ravel(),.1*x.ravel()+.3*y.ravel()]
    q=np.array([grid[:-1,:-1],grid[:-1,1:],grid[1:,1:],grid[1:,:-1]]).reshape(4,-1).T
    w=np.hypot(*v.T[:2])<4.6
    plane,_=fair_patch(v,q,w,1.8,.6)
    np.testing.assert_allclose(plane,v,atol=1e-6)
    v[111,2]+=.85
    answer,stats=fair_patch(v,q,w,1.8,.6)
    np.testing.assert_array_equal(answer[~w],v[~w])
    assert answer[111,2]<v[111,2]-.30
    assert stats['peak_mm']<.60001 and stats['bending'][1]<stats['bending'][0]


def test_bilateral_alar_edges_follow_light_transition_and_ignore_second_crease():
    from scripts.nasal import ridge
    y,x=np.mgrid[:81,:364]
    yy=np.arange(15,67)
    for side in [-1,1]:
        xx=181+side*(50.+.1*yy)
        d=side*(x-181)-50.-.1*y
        img=100+(d<3.)*85+(d<-13.)*110
        pos,values=ridge(img,yy,xx,side,1.)
        assert np.mean(abs(pos-xx-3.*side))<.6
        assert np.min(values)>10
        _,flat=ridge(np.ones_like(x),yy,xx,side,1.)
        assert np.max(flat)<.0001
