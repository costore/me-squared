import numpy as np
import pytest
from scripts import shaft_sheen as sh


def test_select_existing_pale_fibres_and_chin_only():
    q=np.zeros((6,11,2))
    q[...,1]=157
    q[1,:,0]=213
    q[2,:,1]=54
    p=np.full((6,11,3),114.,'f')
    p[3,:,2]=50
    codes=np.array([.93,.93,.93,.93,.01,.42])
    w=sh.support(q,p,codes,'chin')
    assert w[0]>.93 and np.all(w[1:5]==0.) and 0.<w[5]<1.


def test_width_does_not_move_roots_or_change_black_and_large_shafts():
    r=np.full((6,11),.032,'f')
    r[3:]=.08
    r[:,-1]*=.48
    w=np.array([.8,0.,1.,.91,.78,.14])
    changed=sh.calibre(r,w,.91)
    assert np.array_equal(changed[1],r[1]) and np.array_equal(changed[3:,2],r[3:,2])
    assert changed[0,4]>.043 and changed[2,-1]<changed[2,-3]
    assert np.array_equal(sh.calibre(r,w,0),r)
    for weight,amount in [(w,-1.),(w,4.3),(w*2.,1.)]:
        with pytest.raises(ValueError):
            sh.calibre(r,weight,amount)


def test_held_bright_stroke_and_dark_neighbours_keep_their_own_filters():
    y,x=np.mgrid[:85,:120]
    h=(x//8+2*(y//7))%5==2
    w=np.ones(x.shape)
    a=np.full(w.shape,.33)
    a[:,10::9]=.55
    a[2::8]-=.16
    b=.38+.3*(a-.38)
    b1=b.copy()
    b1[~h]=.98
    m=sh.score(a,b,w,h,1.)
    assert m['held']['pale']>0. and m['held']['contrast']>0.
    assert m['held']==sh.score(a,b1,w,h,1.)['held']
    assert sh.score(a,a,w,h,1.)['held']['loss']==0.
    assert sh.better(m,sh.score(a,a,w,h,1.))
    assert not sh.better(m,sh.score(a,b1,w,h,1.))


def test_only_training_pixels_can_select():
    good=dict(fit=dict(loss=.08),held=dict(loss=.1))
    bad=dict(fit=dict(loss=.09),held=dict(loss=.001))
    assert sh.choose([bad,good,bad])==1
