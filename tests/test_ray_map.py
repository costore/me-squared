import numpy as np
import pytest
from scripts.ray_map import recover,faces,reverse,audit
from scripts.raster import sample


def layout():
    y,x=np.mgrid[:10,:11]
    xy=np.stack([x,y],axis=-1).astype('f')
    uv=(xy*2.3+[.93,.16])/24.
    return xy,uv


def test_decode_premultiplied_uv_and_remove_hidden_sites():
    xy,uv=layout()
    white=np.ones(xy.shape[:2])
    white[6,7]=.37
    white[8,3]=0.
    rx=np.dstack([uv[:,:,0],1.-uv[:,:,1],np.ones(xy.shape[:2])])*white[:,:,None]
    screen,trust=recover(rx,(24,24))
    assert np.allclose(screen[4,6],uv[4,6]*24.-.5)
    assert trust[6,7]==0 and trust[8,3]==0 and trust[2,4]==1.
    with pytest.raises(ValueError):
        recover(rx*np.nan,(24,24))


def test_exclude_uv_island_jumps_and_invisible_triangles():
    xy,_=layout()
    xy[:,4:,0]+=74.
    w=np.ones(xy.shape[:2])
    w[6:8,7]=0.
    tri=faces(xy,w,7.)
    assert len(tri)>25
    assert np.all(w.ravel()[tri]>.9)
    assert np.ptp(xy.reshape(-1,2)[tri][:,:,0],axis=1).max()<=1.


def test_rasterize_inverse_and_check_round_trip_at_visible_texels():
    pixel,_=layout()
    uv=pixel*2.+.18
    xy,weight=reverse(uv,np.ones(pixel.shape[:2]),(24,24),(10,11),9.)
    trusted=weight>.51
    y,x=np.nonzero(trusted)
    assert trusted.sum()>177
    assert np.allclose(xy[trusted],(np.c_[x,y]-.18)/2.,atol=.0011)
    delta=sample(uv,xy[trusted])-np.c_[x,y]
    assert np.abs(delta).max()<=.032


def test_audit_true_projection_on_synthetic_texture():
    xy,uv=layout()
    rng=np.random.default_rng(341)
    a=rng.random((24,24,3)).astype('f')
    coords=uv*24.-.5
    actual=sample(a,coords)
    correct=audit(actual,coords,a,np.ones(xy.shape[:2]))
    assert correct['l1']<1.e-6
    wrong=audit(actual,coords+1.,a,np.ones(xy.shape[:2]))
    assert wrong['l1']>.051
