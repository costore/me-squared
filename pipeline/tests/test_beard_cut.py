import numpy as np
import pytest
from scripts import beard_cut as bc


def guides():
    t=np.linspace(0,1,11)
    p=np.stack([np.column_stack([3*i+2.5*t,.065*np.sin(t*np.pi),t*.6-.06]) for i in range(5)])
    return p.astype('f'),np.tile(np.linspace(.038,.013,11),(len(p),1)),np.array([0,.047,.121,.64,.975])


def test_trim_is_rooted_and_does_not_colour_the_whole_beard():
    p,r,c=guides()
    q,b,d=bc.modify(p,r,c,np.array([0,1,1,1,1.]),np.array([0,0,0,1,0.]),[.5,.78,.9,.13,.6])
    np.testing.assert_allclose(q[:,0],p[:,0])
    np.testing.assert_allclose(q[0],p[0])
    assert d[0]==0 and d[3]>.64 and d[-1]<=1. and d[1]<.22
    assert np.max(np.linalg.norm(q[1:,-1]-p[1:,0],axis=1))<1.5
    assert (b>0).all() and (b<=r).all()
    assert np.max(np.linalg.norm(np.diff(q,axis=1),axis=-1))<.29


def test_control_preserves_geometry_at_rest():
    p,r,c=guides()
    q,g,d=bc.modify(p,r,c,np.ones(len(p)),np.ones(len(p)),[1.,1.,0.,0.,0.])
    for a,b in zip([p,r,c],[q,g,d]):
        np.testing.assert_array_equal(a,b)
    for test in [[.08,1.,.3,0,0],[1,1.,0.,float('nan'),0]]:
        with pytest.raises(ValueError):
            bc.modify(p,r,c,np.ones(len(p)),np.ones(len(p)),test)


def test_sparse_evidence_requires_entire_fibre_not_isolated_noise():
    img=np.full((64,99),.39,'f')
    img[10,12:46]=.76
    img[20,18]=.86
    img[30,12:46]=.19
    xy=np.array([np.column_stack([np.arange(14,41),np.full(27,v)]) for v in [10,20,30,40]],'f')
    trust=np.ones(img.shape,'f')
    val=bc.silver(img,xy,trust,1.)
    assert val[0]>.33 and val[1:].max()<.011
    trust[7:13]=0
    assert bc.silver(img,xy,trust,1.).max()<.01


def test_held_colours_do_not_appear_in_fit():
    r=np.random.default_rng(211)
    photo=r.uniform(.18,.63,(83,81)).astype('f')
    image=photo*.93
    mask=np.ones_like(image)
    mask[:,22:35]=0.
    error=bc.discrepancy(photo,image,mask,1.)
    assert error['loss']>0.
    photo[:,22:35]=.96
    assert np.isclose(error['loss'],bc.discrepancy(photo,image,mask,1.)['loss'])
    assert bc.discrepancy(photo,photo,mask,1.)['loss']==0.
    with pytest.raises(ValueError):
        bc.discrepancy(photo,photo,mask*0.,1.)


def test_choice_uses_fit_then_enforces_independent_gate():
    def pair(f,h):
        return {k:dict(loss=v,texture=v,shade=v,detail=v) for k,v in [('fit',f),('held',h)]}
    rows=[pair(1,1),pair(.95,1.05),pair(.97,.9)]
    assert bc.pick(rows)==1
    assert not bc.better(rows[0],rows[1])
    assert bc.better(rows[0],rows[2])


def test_fields_cannot_cut_the_lip_or_change_unrelated_hairs():
    a=dict(lip_upper=[[63,121],[110,107],[156,122]],lip_lower=[[63,121],[110,140],[156,122]],
           alar=[[83,78],[110,83],[136,79]])
    photo=np.zeros((240,221,3),'u1')
    view=dict(ann=a,rgb=photo,row=dict(face_width_px=710.*.333))
    rect,masks,held,px=bc.domain(view)
    x,y,r,b=rect
    assert rect[0]>=0 and rect[2]<=221 and 0<=rect[1]<rect[3]<=240
    assert len(masks)==5 and np.max(np.sum(list(masks.values()),axis=0))<=1.00001
    assert max(img[126-y,110-x] for img in masks.values())==0.
    assert masks['patch'][149-y,110-x]>.52 and masks['chin'][194-y,110-x]>.74
    assert .11<held.mean()<.34


def test_secured_clearance_leaves_already_valid_vertices_untouched():
    p,r,c=guides()
    p[2:,:,2]-=np.linspace(0,.56,11)
    class Plane:
        @staticmethod
        def distance(x):
            return x[...,2],np.broadcast_to(np.array([0.,0.,1.]),x.shape)
    out,info=bc.clearance(p,Plane(),np.ones(len(p))>.5,.12)
    assert info['fixed']==3
    np.testing.assert_array_equal(out[:,0],p[:,0])
    np.testing.assert_array_equal(out[:2],p[:2])
    assert np.min(out[:,-1,2])>.119


def test_export_follows_measured_strands_without_rescaling_neighbours(monkeypatch,tmp_path):
    from scripts.common import write,digest,read
    monkeypatch.setattr(bc,'CP',tmp_path)
    p,r,c=guides()
    s=tmp_path/'old'
    d=tmp_path/'current'
    d.mkdir()
    write(s/'groom.json',dict(beard={'count':len(p)},scalp={'count':11}))
    np.savez(s/'scalp.npz',positions=np.ones((11,6,3)))
    np.savez(d/'bindings.npz',beard=np.ones_like(p[:,0]),scalp=np.ones((11,3)))
    np.savez(d/'cut.npz',p=p,r=r,c=c)
    cfg=dict(hair_variant='old',groom={'beard_length':1.59,'beard_radius':.49},
             optical_scene=dict(filament={'beard':{'roughness':.38}}))
    entry=dict(file='current/cut.npz',sha=digest(d/'cut.npz'))
    bc.persist(d,cfg,entry)
    saved=tmp_path/cfg['hair_variant']
    beard=cfg['optical_scene']['filament']['beard']
    assert digest(saved/'scalp.npz')==digest(s/'scalp.npz')
    assert digest(tmp_path/beard['file'])==beard['sha'] and beard['roughness']==.38
    np.testing.assert_array_equal(np.load(tmp_path/beard['file']),c)
    np.testing.assert_array_equal(np.load(saved/'beard.npz')['positions'],p)
    assert read(saved/'groom.json')['beard']['count']==len(p)
    assert cfg['groom']['beard_length']==cfg['groom']['beard_radius']==1.
    with np.load(d/'bindings.npz') as b:
        assert np.all(b['beard']==0.) and np.all(b['scalp']==1.)
    with pytest.raises(ValueError):
        bc.persist(d,cfg,dict(entry,sha='bad'))
