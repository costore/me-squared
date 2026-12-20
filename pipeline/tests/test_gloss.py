import numpy as np
import pytest
from scripts import gloss


def test_four_independent_skin_channels_have_balanced_bounds_and_an_unseen_mixture():
    rows=gloss.schedule()
    assert np.allclose(rows[0],1.)
    assert len(rows)==11 and np.min(rows)>0
    for i in range(4):
        p,q=np.array(rows[2*i+1:2*i+3])
        assert np.count_nonzero(p!=1.)==np.count_nonzero(q!=1.)==1
        assert np.isclose(p[i]+q[i],2.) and p[i]<1.<q[i]
    assert np.count_nonzero(np.array(rows[-1])!=1.)>=3
    assert rows[-2][0]<.02


def test_estimated_material_response_must_pass_a_mixed_cycles_exposure():
    rows=np.array(gloss.schedule())
    rng=np.random.default_rng(14)
    j=rng.normal(size=(29,33,3,4))*.021
    x=rng.uniform(.25,.66,j.shape[:-1])
    values=np.stack([x+j@(v-1) for v in rows])
    measured=gloss.response(values,rows)
    np.testing.assert_allclose(measured,j,atol=1.e-6)
    ok=gloss.confidence(values,rows,measured,1.)
    assert np.mean(ok)>.96
    values[-1]=2.*values[0]-values[-1]
    assert np.mean(gloss.confidence(values,rows,measured,1.))<.02
    with pytest.raises(ValueError):
        gloss.response(values[:-1],rows)


def test_raw_pore_or_glare_signal_cannot_contaminate_occluded_inputs():
    rng=np.random.default_rng(23)
    detail=rng.normal(size=(37,51,3))
    use=np.ones(detail.shape[:2])
    use[12:24,7:22]=0.
    reference=gloss.mean(detail,use,3.)
    detail[use==0.]=1000.
    np.testing.assert_allclose(gloss.mean(detail,use,3.),reference)


def test_feature_bank_detaches_held_photo_pixels_and_separates_sheen_from_texture():
    y,x=np.mgrid[:75,:107]
    glow=np.float32(.57+.13*np.sin(x/22.))
    sample=np.repeat(glow[:,:,None],3,2)
    active=(x<81).astype('f')
    noise=np.random.default_rng(21).normal(0.,.019,glow.shape).astype('f')
    a=gloss.features(sample,active,1.)
    b=gloss.features(sample+noise[:,:,None],active,1.)
    assert b.shape==(*glow.shape,6)
    assert b[:,:67,-1].mean()>a[:,:67,-1].mean()+.003
    sample[active==0]=.99
    np.testing.assert_array_equal(gloss.features(sample,active,1.),a)


def test_fit_validates_unseen_sheen_and_preserves_excluded_regions():
    rng=np.random.default_rng(321)
    h,w=126,138
    y,x=np.mgrid[:h,:w]
    rows=np.array(gloss.schedule(),'f')
    base=np.full((h,w,3),.57,'f')
    gradient=rng.normal(size=(h,w,3,4)).astype('f')*.0013
    gradient[:,:,:,0]+=.07
    gradient[:,:,:,1]+=.035*np.sin(x[:,:,None]/4.)
    gradient[:,:,:,2]+=.035*np.sin(y[:,:,None]/.57)
    gradient[:,:,:,3]+=.011*rng.normal(size=base.shape).astype('f')
    bank=np.array([base+gradient@(row-1.) for row in rows])
    goal=base+gradient@np.float32([-.29,.092,-.315,-.273])
    weight=np.ones((h,w),'f')
    weight[:,:17]=0.
    controls,diag=gloss.infer(bank,goal,weight,1.)
    assert np.max(abs(controls[:,:10]))<1.e-6
    assert controls[21:-21,35:-18,0].mean()<-.11
    assert diag['held_after']<diag['held_before']*.78
    wrong=goal.copy()
    wrong[gloss.heldout(goal.shape[:2],1.)]=.935
    # Unseen samples do not participate in parameter estimation or line search.
    np.testing.assert_array_equal(controls,gloss.infer(bank,wrong,weight,1.)[0])


def test_uv_remapping_does_not_modify_unseen_texels_or_couple_coat_roughness():
    old=np.full((9,3),.35,'f')
    ids=np.array([1,5,8])
    delta=np.array([[.17,-.13,.31,-.25]]*len(ids))
    updated=gloss.amend('film',old,ids,delta)
    np.testing.assert_allclose(updated[ids],[[.35*1.31,.35*1.17,.35]]*3,rtol=1.e-5)
    np.testing.assert_array_equal(updated[[0,2,3,4,6,7]],old[[0,2,3,4,6,7]])
    for key,col in (('specular',0),('roughness',1),('pores',3)):
        amended=gloss.amend(key,old[:,0],ids,delta)
        np.testing.assert_allclose(amended[ids],.35*(1.+delta[:,col]),rtol=1.e-5)
    assert (old==.35).all()


def test_gate_requires_genuine_held_improvement_and_rejects_local_regression():
    original={part:{split:dict(loss=1.) for split in ['fit','held']} for part in ['all','skin','periocular','forehead']}
    improved={part:{split:dict(loss=.98) for split in ['fit','held']} for part in original}
    evidence=dict(dino=[.051,.0512],aligned=[.91,.91])
    assert gloss.approve(original,improved,evidence)
    improved['all']['held']['loss']=1.
    assert not gloss.approve(original,improved,evidence)
    improved['all']['held']['loss']=.95
    improved['periocular']['held']['loss']=1.06
    assert not gloss.approve(original,improved,evidence)
    improved['periocular']['held']['loss']=.992
    evidence['aligned'][1]=.881
    assert not gloss.approve(original,improved,evidence)


def test_reject_light_samples_from_a_different_capture():
    base=dict(geometry='x',albedo='a',lens='p',sculpt='a',camera={'zoom':1,'shift_x':0.,'shift_y':0.})
    with pytest.raises(ValueError):
        gloss.common_capture(base,dict(base,albedo='b'))
    assert gloss.common_capture(base,dict(base,camera={**base['camera'],'gamma':.92}))
