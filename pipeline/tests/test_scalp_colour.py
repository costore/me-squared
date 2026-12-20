import numpy as np
import pytest
from scripts import scalp_colour as s


def test_orthogonal_units_recover_channel_mixing():
    probes=np.array(s.schedule())
    j=np.array([[.49,.06,.03],[.015,.24,.02],[.014,.03,.21]])
    signal=np.einsum('ec,yxc->eyx',probes[:,:3]-1.,np.tile(j,(7,1,1)))
    a=signal[:,None,:,:]+.43
    assert np.allclose(s.slopes(a),j,atol=1.e-4)
    with pytest.raises(ValueError):
        s.slopes(a[1:])


def test_estimator_keeps_hidden_cells_out_of_the_solution_and_leaves_unlit_fibres_alone():
    y,x=np.mgrid[:97,:121]
    w=(y<94).astype('f')
    held=(x//7+y//8)%5==3
    jac=np.tile(np.diag([.34,.32,.22]),(*x.shape,1,1)).astype('f')
    jac[x<40]=0.
    base=np.full((*x.shape,3),.32,'f')
    photo=base+np.float32([-.022,.009,.027])
    gain=s.response(photo,base,jac,w,held,1.)
    photo[held]=.8
    assert np.allclose(gain,s.response(photo,base,jac,w,held,1.))
    assert np.max(abs(gain[:,:9]))<.003
    assert np.allclose(gain[49,78],[-.0647,.0281,.1227],atol=.019)
    assert not np.any(gain[y>=94])


def test_correct_only_photo_supported_coordinates_without_flattening_variation():
    rng=np.random.default_rng(112)
    raw=rng.uniform(.2,.53,(217,3)).astype('f')
    ids=np.array([3,9,11,12])
    gain=np.tile([-.11,.058,.233],(4,1))
    q=s.change(raw,ids,gain,1.)
    assert (q[ids,0]<raw[ids,0]).all() and (q[ids,2]>raw[ids,2]).all()
    from scripts.regions import linear
    assert np.allclose(linear(q[ids])/linear(raw[ids]),1.+gain)
    assert np.all(q[np.setdiff1d(np.arange(len(q)),ids)]==raw[np.setdiff1d(np.arange(len(q)),ids)])
    with pytest.raises(ValueError):
        s.change(raw,np.array([1,1,2,3]),gain,1.)


def test_objective_tracks_chroma_even_when_luminance_is_unchanged():
    y,x=np.mgrid[:92,:113]
    frame=np.tile((.32+.11*(x%2))[...,None],(1,1,3)).astype('f')
    ctx=dict(photo=frame,weight=np.ones_like(x,'f'),held=(y//12+x//7)%4==0,px=1.)
    a=s.score(ctx,frame+np.float32([-.041,.0,.10]))
    b=s.score(ctx,frame)
    assert b['fit']<a['fit'] and b['held']<a['held'] and b['hue']<a['hue']
    assert s.approve(a,b)
    assert not s.approve(b,a)


def test_check_disjoint_render_slopes_and_refuse_nearly_dark_patch():
    measurements=np.zeros((4,25,30,3),'f')
    with pytest.raises(ValueError):
        s.slopes(measurements)
    ctx=dict(photo=measurements[0],weight=measurements[0,:,:,0],
             held=np.ones((25,30),bool),px=1.)
    with pytest.raises(ValueError):
        s.score(ctx,measurements[1])
