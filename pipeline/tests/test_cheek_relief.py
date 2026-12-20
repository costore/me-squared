"""Physical, measured cheek relief must not change identity-bearing colour or global edges."""
import numpy as np
import pytest
from scripts import cheek_relief as c


def test_zero_and_unit_mix_keep_unsupported_skin_exactly():
    rng=np.random.default_rng(2143)
    weights=np.r_[np.zeros(83),np.ones(1209)]
    slopes=rng.standard_normal((len(weights),2))*.046
    old=c.normals(slopes)
    mold=rng.standard_normal((len(weights),2))*.073
    assert np.array_equal(c.compose(old,mold,weights,[0.,0.,0.]),old)
    changed=c.compose(old,mold,weights,[.41,.29,.46])
    assert np.array_equal(changed[:83],old[:83])
    assert np.mean(abs(changed[83:]-old[83:]))>.004
    normals=2*changed-1.
    assert np.max(abs(np.linalg.norm(normals,axis=1)-1.))<1.e-6
    assert np.all(normals[:,2]>.83)


def test_anatomical_mask_protects_nostrils_lids_upper_lip_and_occiput():
    pos=np.array([[34,2,98],[-30,-4,86],[6,0,112],[31,30,93],[24,-29,87],
                  [51,2,-58],[63,72,57],[31,3,90]],'f')
    out=c.area(pos,np.r_[np.zeros(7),1.])
    assert min(out[:2])>.88
    assert np.all(out[2:]<1.e-8)
    with pytest.raises(ValueError):
        c.area(pos,np.ones(7))


def test_matching_the_mean_slope_cannot_cause_extreme_pits():
    z=np.zeros((385,2))
    z[0]=[60.,-7.]
    old=c.normals(np.zeros_like(z))
    data=c.compose(old,z,np.ones(len(z)),[.94,.6,.4])
    slopes=c.slopes(data)
    assert np.max(np.linalg.norm(slopes,axis=1))<.52
    with pytest.raises(ValueError):
        c.compose(old,z,np.ones(len(z)),[2.,1.,.2])
    with pytest.raises(ValueError):
        c.compose(old,z,np.full(len(z),1.1),[.5,.4,.4])


def test_reference_spectrum_requires_persistent_structure_and_preserved_albedo():
    from scipy.ndimage import gaussian_filter
    rng=np.random.default_rng(3839)
    x=rng.normal(0.,.025,(188,256))
    field=gaussian_filter(x,.82)+.002*np.sin(np.indices(x.shape)[0]*.09)
    seeds=rng.normal(0.,.003,(2,*x.shape))
    reference=.52+field+seeds
    flat=.52+field*.48+seeds
    balanced=.52+field*.95+seeds
    fake=.52+rng.normal(0.,.021,seeds.shape)
    desc=c.relate([flat,balanced,fake,reference])
    assert desc[1]['distance']<desc[0]['distance']*.37 and desc[1]['qualified']
    assert not desc[2]['qualified'] or desc[2]['distance']>desc[0]['distance']
    assert not c.relate([flat,balanced-.035,reference])[1]['qualified']
    with pytest.raises(ValueError):
        c.relate([flat,balanced[0],reference])


def test_choose_requires_better_real_detail_and_stable_coarse_tone():
    base=dict(qualified=True,distance=.20,delta=.0)
    best=dict(base,distance=.14,delta=.005)
    rows=[base,best,dict(best,distance=.11,qualified=False)]
    fields=dict(statistics=[{'rms':.071},{'rms':.09},{'rms':.10}],prior={'rms':.096})
    assert c.choose(rows,fields)==1
    fields['statistics'][1]['rms']=.18
    assert c.choose(rows,fields) is None
    assert not c.retain([base,best],[base,dict(best,qualified=False)])
    assert not c.retain([base,dict(best,distance=.215)],[base,best])
    assert c.retain([base,best],[base,best])


def test_native_check_must_not_reward_artificially_sharpening_one_cheek():
    before=[dict(residual=.033,prior_error=.028,contrast=.894,drift=.0),
            dict(residual=.04,prior_error=.034,contrast=1.04,drift=.0)]
    assert c.signed(before,[dict(before[0],contrast=.90),before[1]])
    assert not c.signed(before,[before[0],dict(before[1],contrast=1.12)])
    assert not c.signed(before,[dict(before[0],prior_error=.031),before[1]])
    assert not c.signed(before,[dict(before[0],drift=.002),before[1]])
