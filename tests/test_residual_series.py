import numpy as np
from scripts.residual_series import spline,basis,cap,information,split,converged,choose,OPT


def test_quadratic_b_splines_are_positive_local_smooth_and_partition_unity():
    x=np.linspace(.5,57.,701)
    p=np.c_[x,10.*np.ones_like(x)]
    m,shape=spline(p,(61,34),8.)
    assert np.allclose(m@np.ones(np.prod(shape)),1.)
    assert np.min(m.data)>=0. and max(np.diff(m.indptr))<=9
    ramp=m@np.tile(np.arange(shape[1]),shape[0])
    assert np.max(np.abs(np.diff(ramp,2)))<1.e-11
    wave=m@np.sin(np.arange(np.prod(shape))*.9484)
    assert np.max(np.abs(np.diff(wave,2)))<.001


def test_tone_is_separate_from_colour_and_cast_shadow_does_not_drive_albedo():
    transform=basis(OPT)
    assert np.linalg.matrix_rank(transform)==8
    radiance=transform[:3,:3]*np.array([.176,.162,.165])[:,None]
    assert np.ptp(radiance[:,0])<.0001
    assert abs(radiance[:,1:].sum(0)).max()<1.e-5
    light=np.ones((3,4))
    blocked=np.ones_like(light)
    support=information(light,blocked,light,light)
    assert support[:,:,:3].max()<.053
    assert support[:,:,5].max()<.45
    allowed=information(light,0.*blocked,light,light)
    assert np.min(allowed)>.965


def test_cumulative_bound_prevents_loop_drift_without_overwriting_previous_fit():
    previous=np.ones((5,6,8))*.617
    large=np.full_like(previous,4.58)
    vector=np.array([.68,.77,.78,.69,.74,.78,.73,.73])
    step=cap(previous,large,vector)
    assert np.max(abs(step+previous)-vector)<.00001
    assert (step>=0.).all()
    assert (cap(large,large,vector)==0.).all()


def test_identical_spatial_hold_out_across_all_alternatives():
    a=np.ones((97,87),'f')
    train,check=split(a,12)
    kept=check.copy()
    assert train.sum()>check.sum()>70 and np.all(train+check==a)
    assert np.all((train*check)==0.)
    train,check=split(.37*a,12)
    assert np.all(check==kept*.37)


def test_loop_has_measurable_plateau_and_both_time_and_round_limits():
    cfg=dict(OPT,patience=2,min_gain=.007,max_minutes=53)
    assert converged([],cfg)==''
    rows=[dict(accepted=True,gain=.017,wall_s=401.)]
    assert converged(rows,cfg)==''
    assert converged(rows+[dict(accepted=True,gain=0.,wall_s=120.)]*2,cfg)=='plateau'
    assert converged(rows+[dict(accepted=True,gain=.016,wall_s=3776.)],cfg)=='time_budget'
    assert converged(rows*len(cfg['scales']),dict(cfg,max_minutes=20000))=='round_budget'


def test_selection_enforces_a_photometric_gain_and_identity_guard():
    record=dict(held=.035,dino=.066,aligned=.878,delta=3.57,face=.84,landmarks=3.1)
    assert choose(record,dict(record,held=.033),OPT)
    assert not choose(record,dict(record,held=.033,face=.73),OPT)
    assert not choose(record,dict(record,held=.038,dino=.058),OPT)


def test_separable_bspline_evaluation_is_identical_to_the_fit_lattice():
    from scripts.residual_series import dense
    rng=np.random.default_rng(894)
    size=49,77
    y,x=np.mgrid[:size[1],:size[0]]
    m,shape=spline(np.c_[x.ravel(),y.ravel()],size,6.41)
    c=rng.normal(size=(np.prod(shape),8))
    regular=dense(c,size,shape,6.41)
    assert np.allclose(regular.reshape(-1,8),m@c,atol=.000001)


def test_training_target_ignores_withheld_highlights_and_moving_shadows():
    from scripts.residual_series import observations
    a=np.full((92,100,3),.4,'f')
    b=a.copy()
    b[56:67,13:33]=.72
    train=np.ones(a.shape[:2],'f')
    train[56:67,13:33]=0.
    source=observations(a,b,train,1.,.9)
    assert abs(source-a).max()<.0001
