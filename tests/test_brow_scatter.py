import numpy as np
from scipy import sparse
import pytest
from scripts import brow_scatter as bs


def test_dual_exposures_are_orthogonal_even_for_two_fibres_in_one_cell():
    f=sparse.csr_matrix(np.array([[.2,.8,0],[.01,.3,1],[0.,0.,1.]]))
    v,k=bs.basis(f,16)
    assert v.shape==(16,6)
    np.testing.assert_allclose(v.T@v,np.eye(6)*16)
    assert set(k[:3]).isdisjoint(set(k[3:]))
    rng=np.random.default_rng(87)
    base=rng.uniform(.2,.4,(1,3))
    width=np.array([[-.09,-.03,0],[-.02,-.034,-.058],[0.,0.,-.04]])
    colour=np.array([[.03,.016,0],[.013,.027,.026],[0.,0.,.057]])
    images=base+v@np.hstack([width,colour]).T
    measured,meta=bs.recover(images,f,k,noise=0.)
    np.testing.assert_allclose(measured.toarray(),np.hstack([width,colour]),atol=1.e-7)
    assert meta['columns']==6 and meta['nonzero']>0


def test_diameter_envelopes_have_two_sided_support_and_respect_cap():
    r=np.array([[.024,.016,.006],[.059,.016,.004],[.012,.003,.002]])
    base=np.array([.009,.035,.02])
    offset,width,tone=bs.extent(r,base)
    assert width[0]>width[1] and width.min()>0. and tone.min()>0.
    assert (r.max(1)*(1+width)<=.077).all() and (offset>=base).all() and (offset+tone<1.).all()
    with pytest.raises(ValueError):
        bs.extent(-r,base)


def test_no_change_at_rest_and_stencil_validation():
    r=np.array([[.034,.016,.006],[.053,.016,.003],[.023,.003,.002]])
    tone=np.array([.01,.02,.03])
    d=np.array([.34,-.13])
    c=np.array([.013,.06])
    v,paint=bs.enact(r,tone,np.array([0,2]),d,c)
    np.testing.assert_allclose(v[0],1.34*r[0])
    np.testing.assert_allclose(v[1],r[1])
    assert abs(paint[0]-.023)<1.e-6 and paint[1]==tone[1]
    with pytest.raises(ValueError):
        bs.enact(r,tone,np.array([2,2]),d,c)
    with pytest.raises(ValueError):
        bs.enact(r,tone,np.array([0,2]),d+2.,c)


def synthetic():
    rng=np.random.default_rng(119)
    h,w=21,31
    B=sparse.random(h*w,16,density=.26,random_state=rng,format='csr')*.084
    base=np.full((h,w),.52)
    target=base+(B@np.linspace(-.5,.5,16)).reshape(h,w)
    weight=np.ones((h,w))
    weight[:,12:17]=0.
    return B,base,target,weight


def test_mixed_frequency_objective_has_correct_adjoint_and_is_local():
    B,base,target,w=synthetic()
    x=np.linspace(-.65,.48,16)
    fn=bs.objective(B,base,target,w,1.)
    value,grad=fn(x)
    rng=np.random.default_rng(108)
    for _ in range(3):
        d=rng.standard_normal(len(x))
        h=1.e-6
        numeric=(fn(x+h*d)[0]-fn(x-h*d)[0])/(2.*h)
        assert np.isclose(numeric,d@grad,rtol=1.e-6,atol=1.e-6)
    target[w==0]=.999
    v,g=bs.objective(B,base,target,w,1.)(x)
    assert np.isclose(v,value)
    np.testing.assert_allclose(g,grad,atol=2.e-9)
    opt,p=bs.fit(B,base,target,w,1.,-np.ones(16),np.ones(16))
    assert p['after']<p['before']*.28 and fn(opt)[0]<fn(x)[0]


def test_reliable_holdout_needs_signed_recovery_not_brightness_bias():
    B,base,target,w=synthetic()
    k=np.random.default_rng(315).choice([-1.,1.],size=(4,B.shape[1]))
    answer=np.asarray(k@B.T)
    ok=bs.evaluate_basis(B,k,answer,w)
    assert ok['corr']>.999 and ok['ratio']<.001
    assert bs.evaluate_basis(B,k,-answer,w)['corr']<-.999
    with pytest.raises(ValueError):
        bs.evaluate_basis(B,k,np.zeros_like(answer),w)


def test_independent_experiment_has_two_controls_and_four_validation_images(tmp_path):
    n=3
    r=np.full((n,11),.032,'f')
    c=np.array([.012,.05,.015],'f')
    mid,w,t=bs.extent(r,c)
    v,labels=bs.basis(sparse.csr_matrix(np.ones((7,3))),16)
    data=dict(r=r,base=c,ids=np.arange(3),center=mid,width=w,tone=t,code=v,tests=v[:4])
    rows=bs.probes(data)
    assert len(rows)==22
    np.testing.assert_array_equal(rows[0][1],c)
    np.testing.assert_allclose(rows[1][1],mid)
    np.testing.assert_allclose(rows[2][0],r*(1.+w[:,None]))
    np.testing.assert_allclose(rows[2][1],mid+t)


def test_optical_bounds_and_enactment_do_not_drop_hidden_strands():
    n=7
    r=np.repeat(np.array([.01,.02,.04,.006,.061,.035,.036])[:,None],11,1)
    c=np.array([0.,.6,.3,.11,.04,.15,.07])
    ids=np.array([1,3,4,5])
    mid,w,t=bs.extent(r[ids],c[ids])
    data=dict(r=r,base=c,ids=ids,center=mid,width=w,tone=t)
    a,b=bs.bounds(data)
    assert (a<=0.).all() and (b>=0.).all()
    for x in [a,b]:
        rad,col=bs.update(data,x,[1.,1.,.1])
        assert np.max(rad)<.077 and np.min(rad)>0. and np.min(col)>=0.
        assert np.max(col)<=1.
        np.testing.assert_array_equal(rad[[0,2,6]],r[[0,2,6]])
    base=bs.update(data,b,[0.,0.,0.])
    np.testing.assert_array_equal(base[0],r)
    np.testing.assert_array_equal(base[1],c)


def test_safety_rejects_high_frequency_regression_even_if_raw_fit_improves():
    def row(cost,energy):
        trial={'cost':cost,'bright':.01,'line':.009,'low':.008,'raw':.021,'bias':.002,'power':energy}
        return dict(held=trial,fit=trial)
    cand=[row(.17,.0148),row(.161,.0168),row(.162,.0141)]
    assert bs.select(cand)==2
    cand[2]['held']=dict(cand[2]['held'],cost=.23)
    assert bs.select(cand)==2 and not bs.guarded(cand[0],cand[2])


def test_reflection_is_anchored_to_actual_parent_and_blends_from_existing_finish():
    parent=dict(groom=dict(specular=dict(brows=.42)),
        optical_scene=dict(filament=dict(brows=dict(roughness=.398)),detailed={}))
    initial=bs.finish(parent,0.)
    assert initial['reflection']==.42 and initial['secondary']==.42*.83 and initial['roughness']==.398
    assert initial['random']==.264
    parent['optical_scene']['detailed']['optics']=dict(shafts=dict(parts=dict(brows=dict(roughness=.33))))
    base=bs.finish(parent,0.)
    result=bs.finish(parent,.76)
    assert base['roughness']==.33 and result['reflection']>initial['reflection'] and result['roughness']<.33
    with pytest.raises(ValueError):
        bs.finish(parent,1.1)


def test_persistent_brows_keep_world_space_coordinates_and_other_groups(tmp_path,monkeypatch):
    from scripts import coverage
    from scripts.common import write
    monkeypatch.setattr(bs,'CP',tmp_path)
    monkeypatch.setattr(coverage,'CP',tmp_path)
    folder=tmp_path/'child'
    base=tmp_path/'source'
    base.mkdir()
    folder.mkdir()
    write(base/'groom.json',dict(brows={},beard={'count':1}))
    np.savez(base/'beard.npz',radii=np.full((1,5),.03))
    old=np.ones((2,3))
    np.savez(folder/'bindings.npz',brows=old,beard=old[:1])
    cfg=dict(hair_variant='source',groom=dict(brows_radius=2.,brows_length=2.),
             optical_scene=dict(filament=dict(brows={}),detailed=dict(optics=dict(shafts=dict(parts=dict(beard={'random':.3}))))))
    p=np.arange(2*11*3,dtype='f').reshape(2,11,3)
    r=np.full((2,11),.034,'f')
    c=np.array([.016,.04],'f')
    bs.persist(folder,cfg,p,r,c,dict(roughness=.285))
    write(folder/'params.json',cfg)
    pos,rad=coverage.read_hair(folder,'brows')
    np.testing.assert_allclose(pos,p)
    np.testing.assert_allclose(rad,r)
    np.testing.assert_allclose(np.load(tmp_path/cfg['optical_scene']['filament']['brows']['file']),c)
    assert cfg['optical_scene']['detailed']['optics']['shafts']['parts']==dict(beard={'random':.3},brows=dict(roughness=.285))
    assert (tmp_path/cfg['hair_variant']/'beard.npz').read_bytes()==(base/'beard.npz').read_bytes()
    np.testing.assert_allclose(np.load(folder/'bindings.npz')['beard'],old[:1])
