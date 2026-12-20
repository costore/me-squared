"""Guide real curves using directional photo evidence, without moving a follicle."""
import numpy as np
import pytest
from scripts import goatee as g


def test_separate_dark_and_pale_response_ignores_held_pixels():
    image=np.full((72,128),.42,'f')
    image[:,24]=.13
    image[:,87]=.68
    mask=np.zeros_like(image,bool)
    mask[31:42,:]=True
    a=g.ridges(image,~mask,1.)
    b=g.ridges(np.where(mask,1.,image),~mask,1.)
    np.testing.assert_allclose(a,b)
    assert a[24,24]>0 and a[24,87]<0 and a[36,24]==0
    with pytest.raises(ValueError):g.ridges(image,np.zeros_like(mask),1.)


def test_constant_plane_and_rotation_consistency():
    p=np.array([[[0.,0,0],[0.1,0,.2],[.3,0,.32],[.56,0,.4]],
                [[2.,3,1],[2.1,3,1.2],[2.3,3,1.32],[2.56,3,1.4]]])
    normals=np.tile([0.,0.,1.],(2,1))
    out=g.steer(p,normals,np.array([np.pi/2,-np.pi/2]),np.array([1.,.75]))
    np.testing.assert_array_equal(out[:,0],p[:,0])
    np.testing.assert_allclose(out[0,-1],[0,.56,.4],atol=1.e-8)
    np.testing.assert_allclose(out[1,-1],[2.,3-.56*.75,1.4])
    np.testing.assert_allclose(out[...,2],p[...,2])
    with pytest.raises(ValueError):g.steer(p,normals*2.,np.array([.1,.2]),np.ones(2))


def test_stroke_selection_prefers_persistent_alignment_to_crossing_one_pixel():
    a=np.full((44,49),.4,'f')
    a[:,12]=.17
    src=g.ridges(a,np.ones_like(a,bool),1.)
    y=np.arange(8,34)
    curve=np.stack([np.column_stack([12+y*0,y]),np.column_stack([y,y])])
    score,matched=g.strength(curve,src,np.ones_like(a,bool),1.,np.ones(2))
    assert min(matched)>.9 and score[0]>score[1]+.01


def test_fair_masked_angular_loss_and_control_depend_only_on_the_selected_partition():
    img=np.full((76,102),.5,'f')
    img[10:50:2,6:22]=.3
    w=np.ones_like(img)
    w[42:]=0.
    assert g.directions(img,img,w,1.)==pytest.approx(0.)
    altered=img.copy()
    altered[44:,8:]=.1
    assert g.directions(img,altered,w,1.)==pytest.approx(0.)
    altered[:,:30]=.45
    assert g.directions(img,altered,w,1.)>0.


def test_search_turns_towards_the_reference_and_respects_held_blocks():
    image=np.full((62,68),.46,'f')
    image[:,24]=.16
    fit=np.ones_like(image,bool)
    fit[:,39:]=False
    p=np.empty((2,11,3))
    p[:]=np.column_stack([np.linspace(2.4,2.13,11),np.linspace(1,2.2,11),np.linspace(-.05,.36,11)])
    p[1,:,0]+=2.6
    n=np.array([[0,0,1]]*2,'f')
    result=g.search(p,n,lambda xyz:xyz[...,:2]*10,image,fit,np.zeros(2),1.)
    assert result['azimuth'][0]<-.11
    assert result['azimuth'][1]==0. and result['scale'][1]==1.
    assert result['support'][0]>.9 and result['support'][1]==0.
    other=g.search(p,n,lambda xyz:xyz[...,:2]*10,np.where(fit,image,1.),fit,np.zeros(2),1.)
    for key in result:
        np.testing.assert_array_equal(result[key],other[key])


def test_fairing_maintains_ends_and_has_reduced_bending():
    p=np.random.default_rng(7).normal(size=(51,11,3)).astype('f')
    keep=p.copy()
    q=g.fair(p)
    np.testing.assert_array_equal(p,keep)
    np.testing.assert_array_equal(q[:,[0,-1]],p[:,[0,-1]])
    assert np.mean(np.diff(q,n=2,axis=1)**2)<.3*np.mean(np.diff(p,n=2,axis=1)**2)


def test_safety_inspects_between_control_points_and_reverts_unsafe_changes():
    class Surface:
        @staticmethod
        def distance(x):
            z=x[...,2].copy()
            z[np.isclose(x[...,0],.55)]-=.35
            return z,np.broadcast_to([0.,0.,1.],x.shape)
    p=np.zeros((4,11,3),'f')
    p[:,:,0]=np.linspace(0,.7,11)
    p[:,:,2]=np.linspace(-.04,.3,11)
    t=p.copy()
    t[0,:,0]=np.linspace(0.,1.,11)
    t[1,-1,2]=.03
    t[2,-1,0]=2.2
    t[3,:,1]=np.linspace(0.,.09,11)
    q,report=g.guard(p,t,Surface())
    np.testing.assert_array_equal(q[:,0],p[:,0])
    np.testing.assert_array_equal(q[[0,2]],p[[0,2]])
    np.testing.assert_array_equal(q[3],t[3])
    assert q[1,-1,2]>=.049 and report['reverted']==2
    with pytest.raises(ValueError):
        g.guard(p,t+.1,Surface())


def test_scoring_on_disjoint_support_rejects_texture_erasure():
    y,x=np.mgrid[:94,:126]
    photo=(.4+.12*np.sin(x*1.47+y*.66)).astype('f')
    held=(x//6+3*(y//6))%5==1
    ctx=dict(held=held,photo=photo,px=1.,parts=dict(
                patch=(y<40).astype('f'),chin=(y>49).astype('f')))
    clean=g.measure(ctx,photo)
    a=g.measure(ctx,np.where(held,photo,.4))
    b=g.measure(ctx,np.where(held,.4,photo))
    assert clean['fit']['loss']==0. and clean['held']['direction']==0.
    assert a['fit']['loss']>.05 and a['held']['loss']==0.
    assert b['fit']['loss']==0. and b['held']['texture']>.04
    assert abs(b['held']['patch']['loss']-b['held']['chin']['loss'])<.04


def test_winner_is_chosen_blind_and_must_then_clear_both_patches():
    x=dict(loss=1.,direction=1.,texture=1.,detail=1.,shade=1.,tone=1.,
               patch=dict(loss=1.),chin=dict(loss=1.))
    fit1=dict(x,loss=.85)
    fit2=dict(x,loss=.90)
    held1=dict(x,loss=.85,patch=dict(loss=1.13))
    held2=dict(x,loss=.8,patch=dict(loss=.96),chin=dict(loss=.91))
    rows=[dict(fit=x,held=x),dict(fit=fit1,held=held1),dict(fit=fit2,held=held2)]
    assert g.winner(rows)==1
    assert not g.admit(rows[0],rows[1])
    assert g.admit(rows[0],rows[2])
    assert not g.admit(rows[0],dict(fit=fit2,held=dict(held2,texture=1.58)))


def test_shaft_controls_are_reversible_and_never_change_an_excluded_root():
    p=np.random.default_rng(5).normal(0,.15,(5,11,3)).astype('f')
    base=dict(p=p.copy(),c=np.full(5,.01,'f'),r=np.full((5,11),.021,'f'))
    ids=np.array([1,3])
    info=dict(azimuth=np.array([.21,.42]),scale=np.array([.83,1.05]),response=np.array([-.06,.04]),
              support=np.ones(2),merit=np.array([.03,.04]),gain=np.array([.004,.016]))
    n=np.tile([0.,0.,1.],(2,1))
    old=g.apply(base,ids,n,info,np.ones(2),[0]*5)
    test=g.apply(base,ids,n,info,np.ones(2),[1]*5)
    for a,b,key in zip(old,test,('p','r','c')):
        np.testing.assert_array_equal(a,base[key])
        np.testing.assert_array_equal(a[::2],b[::2])
    assert .5<test[2][1]<1. and test[2][3]<.02
    np.testing.assert_array_equal(test[0][:,0],p[:,0])
    assert not np.array_equal(test[0][ids,-1],p[ids,-1])
    with pytest.raises(ValueError):
        g.apply(base,ids,n,info,np.ones(2),[1.1]*5)
