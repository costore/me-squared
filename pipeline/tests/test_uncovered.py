import numpy as np
from scripts import uncovered as u


def test_naked_mapping_is_distinct_from_the_frame_projection_and_preserves_full_scale():
    plan=u.plan('v43','sha')
    assert plan['without']=='05 • Spectacles'
    assert plan['options']['percent']>=100
    assert plan['sha']=='sha' and plan['parent']=='v43'


def test_footprint_projection_measures_visibility_loss_through_the_real_frame():
    yy,xx=np.mgrid[:43,:54]
    aperture=np.full(xx.shape,.93,'f')
    seen=np.full(xx.shape,.92,'f')
    seen[:,13:21]=0.
    aperture[:6,:7]=0.
    uv=np.dstack([xx,yy]).astype('f')
    obs=np.full(xx.shape,1.,'f')
    obs[:,11:24]=.36
    results=u.occluded(uv,aperture,seen,obs)
    assert np.min(results[:,13:21])>.95 and not np.any(results[:6,:7])
    assert results[:,34:].max()==0.
    # A cast shadow or hair by itself must not count as a hidden frame.
    obs.fill(1.)
    assert not u.occluded(uv,aperture,seen,obs).any()


def test_anchor_is_local_to_the_missing_ring_and_never_overrides_high_confidence_evidence():
    yy,xx=np.mgrid[:325,:710]
    frame=(abs(np.hypot(xx-194.,yy-167.)-81.)<8.).astype('f')
    quality=np.clip((abs(np.hypot(xx-194.,yy-167.)-81.)-9.)/24.,0,1).astype('f')
    valid=np.ones_like(frame)
    valid[:,205:212]=0
    core,support=u.support(frame,quality,valid,1.)
    assert np.mean(core[(frame>.5)&(valid>.5)])>.94
    assert core[(quality>=.955)|(valid==0.)].max()==0.
    assert np.max(support[core>.03])<1.e-5
    assert np.mean(support[:,626:])==0.


def test_multiscale_fill_ignores_the_unknown_data_and_keeps_a_linear_skin_gradient():
    yy,xx=np.mgrid[:162,:237]
    img=np.stack([.27+xx*.00041,.24+yy*.00048,.13+xx*.00011],-1).astype('f')
    target=(np.hypot(xx-113,yy-78)<23.)
    edited=img.copy()
    edited[target]=.98
    r=u.harmonic(edited,target)
    assert np.max(abs(r[target]-img[target]))<.0036
    assert np.array_equal(r[~target],img[~target])
    np.testing.assert_allclose(r,u.harmonic(img,target),atol=2.e-6)


def test_texture_quilting_is_deterministic_local_and_cannot_use_unobserved_charts():
    yy,xx=np.mgrid[:214,:301]
    goal=(np.abs(np.hypot(xx-143,yy-100)-49.)<15.).astype('f')
    available=(np.abs(np.hypot(xx-143,yy-100)-49.)>19.).astype('f')
    rgb=np.random.default_rng(5).normal(.36,.016,(214,301,3)).astype('f')
    opt=dict(u.OPT,patch=21,step=10,candidates=13,seed=5103)
    m,info=u.quilt(rgb,goal,available,opt)
    assert np.max(abs(m[goal<.01]))==0. and .005<m[goal>.9].std()<.035
    assert info['patches']>30 and info['unique']>=17
    rgb[available==0.]=.89
    n,check=u.quilt(rgb,goal,available,opt)
    np.testing.assert_allclose(m,n,atol=5.e-7)
    assert info['signature']==check['signature']


def test_cycle_measure_of_recovered_skin_detects_a_flat_ring_and_avoids_harsh_noise():
    y,x=np.mgrid[:173,:263]
    d=abs(np.hypot(x-119,y-83)-52.)
    core=np.float32(d<11.)
    reference=np.float32((d>15.)&(d<38.))
    source=np.random.default_rng(748).normal(.57,.017,x.shape).astype('f')
    hollow=source.copy()
    hollow[d<13.]=.57
    noisy=source+(source-.57)*core*2.9
    smooth=u.quality(hollow,core,reference,1.)
    sharp=u.quality(noisy,core,reference,1.)
    correct=u.quality(source,core,reference,1.)
    assert smooth['loss']>correct['loss']+.38
    assert sharp['loss']>correct['loss']+.26


def test_blending_does_not_modify_primary_texture_or_observed_skin():
    y,x=np.mgrid[:96,:131]
    old=np.repeat((.61+.009*np.sin(.37*x))[...,None],3,axis=2).astype('f')
    before=old.copy()
    core=np.float32((x>48)&(x<73))
    filled=np.zeros_like(old)+.66
    patch=np.repeat((np.cos(x*3.1)*.017)[...,None],3,2)
    v=u.combine(old,core,filled,patch,.68,.78)
    assert np.array_equal(old,before)
    assert np.array_equal(v[core==0],old[core==0])
    assert np.max(abs(v-old))<.102 and np.mean(v[core>0])>.61


def test_actual_occlusion_atlas_does_not_extend_into_eyes_or_reliable_neighbourhoods():
    import cv2 as cv
    yy,xx=np.mgrid[:315,:526]
    shade=(abs(np.hypot(xx-231.,yy-146.)-78.)<14.).astype('f')
    safe=np.ones_like(shade)
    safe[8:32]=0
    visible=np.ones_like(shade)
    visible[:93]=0.
    trust=1.-cv.GaussianBlur(shade,(0,0),6.)
    alpha,material=u.masks(shade,trust,safe,visible,1.)
    assert not alpha[:93].any()
    assert np.count_nonzero(alpha>.63)>2512
    assert not np.any(material[:93])


def test_uv_frame_filter_keeps_two_lenses_and_excludes_arms_over_the_ear_and_outliers():
    y,x=np.ogrid[:240,:526]
    frame=np.maximum.reduce([np.float32(abs(np.hypot(x-c,y-114.)-62.)<5.) for c in [174.,348.]])
    frame[17:25,23:34]=.32
    frame[187:190,35:41]=.92
    frame[10,480]=.17
    a=u.bridge(frame)
    assert not a[:,:81].any() and not a[:,439:].any()
    np.testing.assert_allclose(a[:,95:420],frame[:,95:420])


def test_visibility_control_requires_congruent_projection_and_disjoint_physical_lighting():
    rec=dict(device='CPU',camera=[.31,.23],model='source',settings='plan',crop=[3,6,20,90])
    a,b=[dict(rec,light=k,index=0) for k in ['capture','portrait']]
    assert u.congruent([a,b,dict(a,index=1),dict(b,index=1)],2)
    assert not u.congruent([a,b,dict(a,index=1,device='GPU'),dict(b,index=1)],2)
    assert not u.congruent([a,b,dict(a,index=1),dict(b,index=1,camera=[0.,2.])],2)
    assert not u.congruent([a,a,dict(a,index=1),dict(b,index=1)],2)


def test_a_sharper_bare_eye_region_cannot_excuse_a_local_highlight_or_an_observed_frame_defect():
    basic=dict(loss=.413,tail=.108,shift=.0)
    goal=dict(loss=.285,tail=.112,shift=.021)
    assert u.better(basic,goal)
    assert not u.better(basic,dict(goal,tail=.18))
    assert not u.better(basic,dict(goal,shift=.092))
    assert not u.better(basic,dict(goal,loss=.412))


def test_phase_break_preserves_primary_data_and_reduces_repeated_parallel_streaks():
    y,x=np.mgrid[:170,:310]
    a=np.repeat(np.sin(2.*np.pi*(x-y)/13.)[...,None],3,axis=2).astype('f')*.019
    m=np.ones(x.shape,'f')
    m[:24]=0.
    b=u.dephase(a,m)
    assert np.array_equal(b[:24],a[:24])
    assert b[32:].std()>.008
    assert np.mean(abs(b[32:-14,20:-14]-b[32:-14,33:-1]))>.004
    np.testing.assert_array_equal(u.dephase(a,m),b)


def test_relight_choice_is_scored_by_training_area_and_confirmed_on_two_independent_images():
    def f(value):
        return dict(loss=value,shift=.0068,tail=.042)
    def case(i,value):
        return dict(index=i,fit=[f(value),f(value+.02)],held=[f(value+.03),f(value-.01)])
    trial=case(1,.21)
    trials=[case(0,.427),trial,case(2,.27)]
    assert u.winner(trials)==1 and u.supported(trials[0],trial)
    trial['held'][1]=f(.51)
    assert u.winner(trials)==1
    assert not u.supported(trials[0],trial)


def test_trial_projection_is_aligned_to_the_camera_and_holds_out_spatial_blocks():
    roi=np.zeros((768,1040),'f')
    roi[411:514,282:688]=1.
    crop=u.rectangle(roi,.88)
    assert crop[0]<282 and crop[1]<411 and crop[2]>688 and crop[3]>514
    a,b=u.partitions(roi,.88)
    assert not np.any(a*b)
    assert .12<b.sum()/roi.sum()<.30
    assert np.all(a+b<=roi) and a.sum()+b.sum()<.93*roi.sum()


def test_tangent_intensity_differs_only_in_the_missing_region_and_never_changes_coating():
    core=np.zeros((59,74),'f')
    core[13:55,26:51]=1.
    img=np.full((59,74,3),.54,'f')
    a=u.relief(img,core,.37)
    assert np.all(a[...,0][core>.7]>.62)
    assert np.array_equal(a[...,1:],img[...,1:])
    assert np.array_equal(a[core==0],img[core==0])


def test_lensless_score_identifies_detail_restoration_but_bounds_flicker_and_colour():
    rng=np.random.default_rng(211)
    x,y=np.meshgrid(np.arange(273),np.arange(175))
    z=np.abs(np.hypot(x-122.,y-82.)-51.)
    area=(z<11).astype('f')
    mask=(z>18.).astype('f')
    truth=.42+rng.normal(0,.019,x.shape).astype('f')
    bad=truth.copy()
    bad[z<13.]=.42
    held=area*(x<124)
    a=u.judge(bad,bad,held,mask,1.)
    b=u.judge(truth,bad,held,mask,1.)
    c=u.judge(truth+.072,bad,held,mask,1.)
    assert u.better(a,b)
    assert not u.better(a,c)


def test_quality_gate_excludes_colour_shift_visible_through_the_lens():
    signals=dict(dino=np.array([.05,.05]),aligned=np.array([.90,.901]),
                 regional=np.array([[.055,.07],[.056,.069]]))
    assert u.safe([3.4,3.421],[6.718,6.788],signals)
    assert not u.safe([3.4,3.561],[6.718,6.788],signals)
    assert not u.safe([3.4,3.404],[6.718,6.771],dict(signals,aligned=[.90,.869]))
