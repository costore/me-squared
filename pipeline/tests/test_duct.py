import numpy as np
import pytest
from scripts.duct import fold, continuation, identify, choose, OPT


def test_duct_continuation_ignores_single_pixel_noise_and_finds_two_visible_islands():
    f=np.zeros((60,120),bool)
    f[10:45,17:39]=True
    f[24:37,45:60]=True
    f[35,101]=True
    a=continuation(f,6)
    assert a['regions']==2 and .18<a['secondary']<.21
    assert .9<a['widest_break_px']<1.1
    f[25:31,38:46]=True
    b=continuation(f,6)
    assert b['regions']==1 and b['secondary']==0 and b['widest_break_px']==0


def test_no_ray_miss_is_treated_as_an_exposed_fold():
    a=np.zeros((6,6,3))
    a[...,0]=.1
    a[2:4,1:5,1]=.09
    a[:,3:,2]=.08
    assert identify(a).sum()==4
    assert not identify(np.zeros_like(a)).any()


def test_soft_fold_does_not_move_scleral_attachment_or_boundary_and_is_depth_only():
    p=np.zeros((24,14,3),float)
    p[:,:,0]=np.arange(24)[:,None]*.166
    p[:,:,1]=np.arange(14)[None,:]*.15
    a=fold(p,OPT['probes'][3])
    assert np.allclose(a[:,:,:2],p[:,:,:2])
    assert np.allclose(a[[0,-1]],p[[0,-1]])
    assert np.allclose(a[:,[0,-1]],p[:,[0,-1]])
    assert .18<np.max(a[:,:,2])<.77
    assert a[7,6,2]>a[7,0,2]
    with pytest.raises(ValueError):
        fold(p,[-.2,.2,.18,.07])


def test_choice_prefers_the_smallest_natural_continuation_and_rejects_large_area_changes():
    def rec(parts,pixels):
        return dict(regions=parts,secondary=.2*(parts-1),widest_break_px=parts-1,pixels=pixels)
    def row(step,*views):
        return dict(views=list(views),max_mm=step,cosine=.82)
    studies=[row(0.,rec(2,121),rec(2,130)),row(.2,rec(1,143),rec(2,133)),
             row(.33,rec(1,140),rec(1,142)),row(.39,rec(1,150),rec(1,151)),
             row(.05,rec(1,350),rec(1,405))]
    assert choose(studies,OPT)==2
    assert choose(studies[:1]+studies[-1:],OPT)==0
