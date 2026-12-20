import numpy as np
import pytest
from scripts import scleral


def test_identify_wet_layer_materials_with_paired_cycles_contrasts():
    design=np.array(scleral.experiments())
    assert design.shape==(18,8)
    assert np.all(design[0]==0.) and np.all(np.abs(design[-1])<1.)
    basis=design[1:-1]
    np.testing.assert_allclose(basis.T@basis,16*np.eye(8))
    assert all((-x==basis).all(1).any() for x in basis)
    rng=np.random.default_rng(73)
    response=rng.normal(0.,.2,(9,13,3,8))
    frames=np.array([.4+response@x for x in design])
    recovered=scleral.estimate(frames,design)
    np.testing.assert_allclose(recovered,response,atol=1.e-6)
    with pytest.raises(ValueError):
        scleral.estimate(frames[:12],design[:12])


def test_bilateral_constraints_preserve_the_colour_difference_in_the_two_eyes():
    a,b=np.float32([.74,.56,.32]),np.float32([.79,.62,.54])
    for v in scleral.experiments():
        limits=scleral.material(v)
        for k in ['sclera','iris','lake']:
            gain=np.array(limits[k]['gain'])
            assert np.all(gain>.62) and np.all(gain<1.48)
            np.testing.assert_allclose(a*gain/(b*gain),a/b,rtol=1.e-5)
            assert limits[k]['roughness']>0. and limits[k]['specular']>0.
    assert all(np.allclose(list(r.values())[:1],1.) for r in scleral.material([0.]*8).values())


def test_refracted_classes_exclude_pupil_and_preserve_each_side_in_both_splits():
    im=np.zeros((85,278,3),'f')
    for x in [58,202]:
        im[14:71,x-44:x+44,0]=1.
        im[20:66,x-19:x+19]=[0.,1.,0.]
        im[26:51,x-9:x+9]=[0.,0.,1.]
        im[23:55,x+29:x+41]=[1.,1.,0.]
    zones,held=scleral.zones(im,[[58,40,18],[202,40,18]],1.)
    assert len(zones)==6
    for k,v in zones.items():
        assert not (v[im[:,:,2]>.8]>0).any()
        assert v[held].sum()>10 and v[~held].sum()>10
    assert np.all(np.sum(list(zones.values()),axis=0)<=1.0001)
    with pytest.raises(ValueError):
        scleral.zones(im*0.,[[58,40,18],[202,40,18]],1.)


def test_tissue_regression_cannot_fit_held_pixels_or_use_neighbouring_highlights():
    seed=np.random.default_rng(46)
    h,w=43,78
    rng=seed.normal(size=(h,w,3,8))*.005
    rng[:,:,:,1]=.037
    rows=np.asarray(scleral.experiments())
    scale=np.float32([.1,-.49,.56,.1,-.17,-.15,.42,-.21])
    origin=seed.uniform(.17,.41,(h,w,3))
    goal=origin+rng@scale
    bank=np.float32(np.stack([origin+rng@v for v in rows]))
    weight=np.ones((h,w),'f')
    weight[:,:20]=0.
    x,proof=scleral.solve(bank,goal,weight)
    assert np.all(np.abs(x)<=scleral.OPT['limits'])
    assert x[1]<-.35
    assert proof['loss'][1]<proof['loss'][0]*.29
    goal[weight==0]=.95
    np.testing.assert_allclose(scleral.solve(bank,goal,weight)[0],x)
    with pytest.raises(ValueError):
        scleral.solve(bank,goal,weight*0.)


def test_an_eye_variant_must_improve_each_split_not_just_the_worst_hotspot():
    start={'fit':1.,'held':1.,'regional':{'L':1.,'R':1.}}
    better={'fit':.96,'held':.978,'regional':{'L':1.,'R':.959}}
    assert scleral.approve(start,better)
    assert not scleral.approve(start,dict(better,held=1.))
    assert not scleral.approve(start,dict(better,regional={'L':1.09,'R':.812}))


def test_validation_does_not_reward_clipping_the_lacrimal_highlight():
    n=61
    target=np.full((n,n,3),.16,'f')
    target[25:30,25:30]=.31
    hot=target.copy()
    hot[25:30,25:30]=.99
    regions={'lake.L':np.ones((n,n),'f')}
    i,j=np.ogrid[:n,:n]
    held=(i+j)%3==0
    score=scleral.score(target,hot,regions,held)
    assert score['held']>0. and score['fit']>0. and score['regional']['lake.L']>0.
    assert scleral.approve(score,scleral.score(target,target,regions,held))
