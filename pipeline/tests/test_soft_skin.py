import numpy as np
import pytest
from scripts import soft_skin as ss


def domain():
    roi=np.ones((66,78),'f')
    roi[:5]=0.
    x=np.linspace(.25,.42,78,dtype='f')[None,:,None]
    img=np.ones((*roi.shape,3),'f')*x
    j=np.zeros((*img.shape,8),'f')
    j[...,:3]=np.eye(3)*.39
    j[...,4]=.05
    j[...,7]=.018
    return roi,img,j


def test_recovery_uses_spatial_holdout_during_fit_and_no_other_samples():
    w,c,j=domain()
    hold=ss.split(w.shape,.65)
    assert .11<hold.mean()<.39
    requested=np.full_like(c,.04)
    delta=ss.solve(j,j,requested,w,hold,np.zeros_like(c),.65)
    assert np.max(abs(delta[w==0]))==0.
    out=np.einsum('hwck,hwk->hwc',j,delta)
    assert np.mean(out[w>0])>.009 and np.mean(out[hold&(w>0)])>.004
    requested[hold]=-.22
    check=ss.solve(j,j,requested,w,hold,np.zeros_like(c),.65)
    np.testing.assert_allclose(delta,check,atol=3.e-7)
    assert np.all(abs(delta)<=np.array(ss.OPT['bound'])+1.e-5)


def test_second_physical_rig_discourages_solutions_that_only_fit_the_original_light():
    w,c,j=domain()
    hold=ss.split(w.shape,.85)
    requested=np.full_like(c,.04)
    def proposal(scale):
        return ss.solve(j,j*scale,requested,w,hold,np.zeros_like(c),.85)
    gain=np.einsum('hwck,hwk->hwc',j,proposal(1.))
    restrained=np.einsum('hwck,hwk->hwc',j,proposal(12.))
    assert np.std(gain)<.02 and abs(restrained.mean())<gain.mean()*.4
    with pytest.raises(ValueError):
        proposal(np.nan)


def test_intrinsic_prior_preserves_uniform_skin_and_does_not_include_an_occluder():
    w,c,j=domain()
    rgb=c*0.+[.319,.203,.131]
    pp=ss.prior(rgb,w,.6)
    assert np.max(abs(pp))<1.e-5
    rgb[:5]=.95
    np.testing.assert_allclose(ss.prior(rgb,w,.6),pp,atol=1.e-6)
    rgb[25:40,25:43]*=[.65,1.,1.3]
    cc=ss.prior(rgb,w,.6)
    assert cc[34,34,0]>0. and cc[34,34,2]<0. and not np.any(cc[:5])


@pytest.mark.parametrize('name,indices',[
    ('albedo',[0,1,2]),('roughness',[3]),('specular',[4]),('subsurface',[5]),
    ('pores',[6]),('film',[6,7,None])])
def test_measured_perturbations_match_actual_blender_inputs(name,indices):
    ids=np.array([1,4])
    delta=np.broadcast_to(np.arange(8,dtype='f')*.03,(len(ids),8)).copy()
    old=np.ones((7,3) if len(indices)>1 else (7,),'f')*.38
    current=ss.amend(name,old,ids,delta)
    if name=='albedo':
        from scripts.regions import linear
        old,current=linear(old),linear(current)
    ratio=(current/old).reshape(7,-1)
    np.testing.assert_allclose(ratio[[0,2,3,5,6]],1.)
    desired=[[1.+d*.03 if d is not None else 1. for d in indices]]*2
    np.testing.assert_allclose(ratio[ids],desired,atol=4.e-6)


def test_worse_relight_or_too_much_loss_of_actual_fine_detail_cannot_pass_on_matched_rgb_alone():
    before={'fit':.025,'held':.022,'detail':.009,'studio':.093}
    good=dict(before,fit=.023,held=.019,studio=.089)
    assert ss.gate(before,good)
    for field,err in [('held',.026),('detail',.018),('studio',.106)]:
        assert not ss.gate(before,dict(good,**{field:err}))


def test_evidence_requires_display_fidelity_and_preserves_spatial_frequencies():
    w,c,_=domain()
    y,x=np.ogrid[:w.shape[0],:w.shape[1]]
    photo=c+(.016*np.sin(x*1.9))[...,None]
    h=ss.split(w.shape,.6)
    a=ss.compare(photo,photo,c,c,w,h,.6)
    b=ss.compare(c,photo,c,c,w,h,.6)
    assert a['held']<1.e-6 and a['detail']<b['detail'] and b['fit']>.003
    c[~h]=photo[~h]
    assert ss.compare(c,photo,c,c,w,h,.6)['held']==pytest.approx(b['held'])


def test_consistent_measurement_includes_all_rigs_and_excludes_the_independent_probe_error(tmp_path,monkeypatch):
    h,w=16,22
    bank=np.ones((12,h,w,3),'f')*.16
    bank[9,4:12]+=.10
    monkeypatch.setattr(ss,'images',lambda *a:bank)
    rig=ss.measure(tmp_path,(1,2,23,18),dict(gamma=.71,exposure=.11))
    assert rig['jacobian'].shape==(h,w,3,8)
    assert rig['trust'][0].mean()>rig['trust'][6].mean()
    assert rig['albedo'].shape==rig['rgb'].shape


def test_actual_validation_pair_must_use_the_same_camera_seed_and_hardware():
    a=dict(rig='capture',camera=[42.0,[0.,1.]],device='GPU',crop=[0,2,5,9],scene='one',number=0)
    b=dict(a,scene='two')
    settings=dict(resolution=[10,18],settings={'seed':3},rig='capture',steps=stubs())
    assert ss.compatible(a,b,settings,dict(settings,model='next'))
    for bad in [dict(b,device='CPU'),dict(b,crop=[0,2,4,8]),dict(b,camera=[36.0]),dict(b,number=10)]:
        assert not ss.compatible(a,bad,settings,settings)
    assert not ss.compatible(a,b,settings,dict(settings,settings={'seed':5}))


def stubs():
    return [dict(gain=[1.]*8)]


def test_skin_region_calibration_rejects_moved_optical_or_edited_pigment_samples():
    reference={'camera':dict(zoom=1.,shift_x=.01,shift_y=0.),'material':{'roughness':1.}}
    with pytest.raises(ValueError):
        ss.identical(reference,dict(reference,camera=dict(zoom=1.,shift_x=0.,shift_y=0.)))
    ss.identical(reference,dict(reference,quality=129))
    ids=np.array([1,6,9])
    raw=np.zeros((4,4,3),np.uint16)
    delta=raw.copy()
    delta[0,2]=3
    assert ss.unchanged(raw,delta,ids)
    delta[1,2]=5
    assert not ss.unchanged(raw,delta,ids)


def test_candidate_local_evidence_does_not_hide_a_regression_under_real_whole_face_lighting():
    before={'fit':.025,'held':.022,'detail':.009,'studio':.093,'chroma':.006}
    good=dict(before,fit=.023,held=.019,studio=.089)
    valid=dict(dino=np.array([.05,.0501]),aligned=np.array([.85,.85]),
              regional=np.array([[.02,.06,.04],[.02,.06,.04]]))
    assert ss.approve(before,good,before,good,valid,[3.51,3.49])
    assert not ss.approve(before,good,before,dict(good,held=.026),valid,[3.51,3.49])
    assert not ss.approve(before,good,before,good,dict(valid,dino=[.05,.054]),[3.51,3.49])
