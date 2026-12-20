import numpy as np
import pytest
from scripts import ocular_strips as o


def test_corneal_bands_favour_true_streaks_over_single_sparkles():
    x,y=np.meshgrid(np.arange(63.),np.arange(51.))
    w=((x-31)**2+(y-23)**2<21**2).astype('f')
    ref=.087+.32*np.exp(-((x-26.)/1.71)**2-((y-24)/9.)**2)
    alt=.087+.32*np.exp(-((x-26.)/1.71)**2-((y-24)/2.)**2)
    score=o.rating(ref,alt,w,1.)
    assert score['sustained']>.001 and score['peaks']>.001 and score['loss']>.001
    assert o.rating(ref,ref,w,1.)['loss']<1e-8
    alt[w==0]=.52
    assert o.rating(ref,alt,w,1.)==score


def test_consistent_axes_predict_two_distinct_lamp_lengths():
    s=np.linspace(-1.,1.,16)
    coord=np.c_[.011*s,.003*np.sin(s*3.),.165*s]+[.24,-.71,.01]
    a=o.plane(coord,[0.,-.091,.034])
    major=np.array(a['up'])
    side=np.array(a['horizontal'])
    assert major[2]>.97 and abs(side@major)<1e-6
    assert a['height']>.25 and a['width']<.034
    with pytest.raises(ValueError):
        o.plane(coord[:1],[0.,0.,0.])


def test_ray_groups_require_contiguous_responding_iris_sectors():
    x,y=np.meshgrid(np.arange(40.),np.arange(31.))
    w=((x-20)**2+(y-15)**2<13**2)
    a,b=o.reserve(x,y,1.)
    assert not np.any(a&b) and np.all(a|b) and b[w].sum()>45
    r=o.active(np.array([[9,3],[12,9],[0,0]]),w)
    assert r.tolist()==[False,True,False]


def test_fitted_plane_agrees_with_reverse_rays_in_an_oblique_frame():
    from scripts.window_fit import project
    t=np.linspace(-.14,.14,24)
    xyz=np.c_[t*.31+.115,np.full(24,-.59),.032+t]
    target=np.array([.0,-.091,.034])
    plan=o.aperture(xyz,target,2,0,.035,.013)
    assert plan['interface']==2 and plan['eye']==0
    assert plan['size'][1]>.24 and plan['size'][0]<.068
    p=np.zeros_like(xyz)+target
    uv=project(p,xyz-p,plan)
    assert np.max(np.abs(uv[:,0]))<.001 and np.max(np.abs(uv[:,1]))<plan['size'][1]*.5


def test_oriented_streak_detector_has_no_test_leakage_or_isolated_sparkles():
    y,x=np.mgrid[:63,:78]
    w=((x-41)**2+(y-31)**2<23**2).astype(float)
    obs=(.064+.27*np.exp(-((x-34.)/1.12)**2-((y-33)/6.72)**2))
    obs[30,47]=.98
    initial=obs*0.+.064
    a,b=o.reserve(x,y,1.)
    found=o.ridges(obs,initial,w*a,1.)
    center=found[0]['center']
    assert abs(center[0]-34)<2 and abs(center[1]-33)<5
    assert abs(found[0]['direction'][1])>.91
    assert all(np.linalg.norm(np.array(u['center'])-[47,30])>3 for u in found)
    obs[b]=1.
    assert found==o.ridges(obs,initial,w*a,1.)


def test_corneal_study_cannot_change_eye_size_or_shift_axis():
    tones=dict(front=.96,back=.55,iris=[.91,1.08],sclera=[.94,1.01],strength=.81)
    assert o.valid(tones)
    assert not o.valid(dict(tones,back=0))
    assert not o.valid(dict(tones,axis_shift_rad={'L':[.057,0]}))
    assert not o.valid(dict(tones,iris=[1.58,1.03]))


def test_held_out_glints_must_survive_a_second_exposure():
    ref=dict(loss=.083,peaks=.012,raw=.031,sustained=.008)
    x=dict(ref,loss=.078,peaks=.011,raw=.03,sustained=.007)
    before=[ref,ref]
    assert o.better(before,[x,x])
    assert not o.better(before,[x,dict(ref,peaks=.021)])
    assert not o.better(before,[x,dict(ref,loss=.087)])
    candidate={'fit':[x,x],'held':before}
    assert o.choose([{'fit':before,'held':before},candidate])==1
    assert not o.better(before,candidate['held'])


def test_recovered_light_contributions_are_independent_and_bounded():
    codes=o.schedule(4,4)
    assert codes.shape==(19,8)
    assert np.all(codes[:,:4]>=.18) and np.all(codes[:,4:]>0)
    assert np.max(abs((codes[:16]-codes[:16].mean(0)).sum(0)))<1.e-7
    rng=np.random.default_rng(319)
    columns=rng.random((8,90,3))*.063
    base=rng.random((90,3))*.045+.08
    photo=base+np.einsum('ja,anc->jnc',codes,columns)
    y=base+np.einsum('a,anc->nc',[2.,1.,1.,.58,1.1,1.,.74,1.],columns)
    weight=np.ones(90)
    weight[:11]=0
    levels,proof=o.radiometry(photo,y,weight,codes,4)
    assert proof['held']<1e-6 and proof['after']<.5*proof['before']
    assert levels.shape==(8,) and levels[0]>1.47 and levels[3]<.86
    y[:11]=.98
    np.testing.assert_allclose(o.radiometry(photo,y,weight,codes,4)[0],levels)
    with pytest.raises(ValueError):
        o.schedule(8,8)


def test_train_only_rank_rewards_improving_both_irises_over_a_one_sided_fit():
    base=dict(loss=.093,peaks=.012,raw=.036,sustained=.007)
    high=dict(base,loss=.079)
    low=dict(base,loss=.094,peaks=.0123)
    even=dict(base,loss=.088,peaks=.0115)
    r=[dict(fit=[base,base]),dict(fit=[low,high]),dict(fit=[even,even])]
    assert o.choose(r)==2
