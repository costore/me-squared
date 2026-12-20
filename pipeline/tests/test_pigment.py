import numpy as np


def test_unobserved_glasses_never_leave_a_mark_and_surviving_colour_is_smooth():
    from scripts.pigment import gradient
    h,w=112,223
    y,x=np.mgrid[:h,:w]
    observed=np.broadcast_to([.74,.57,.46],(h,w,3)).copy()
    current=np.broadcast_to([.69,.53,.44],(h,w,3)).copy()
    mask=np.abs(y-.15*x-35)<5.
    observed[mask]=.005
    current[mask]=.95
    change=gradient(observed,current,1.-mask,1.,.83,[.87,.95,.76,.52])
    assert np.isfinite(change).all() and change[mask].min()>.032
    assert np.percentile(change.std((0,1)),95)<.006


def test_lips_keep_fine_structure_when_studio_edge_is_relaxed():
    from scripts.pigment import soften_lips
    h,w=117,196
    y,x=np.mgrid[:h,:w]
    lip=((y>=39)&(y<80)).astype('f')
    base=.47+np.sin(x*1.784)*.018-.16*lip
    texture=np.broadcast_to(base[:,:,None],(h,w,3))
    new=soften_lips(texture,lip,1.,.69)
    assert np.isfinite(new).all()
    assert np.abs(new[38]-new[39]).mean()<.079
    assert np.std(new[62,:,0])>=.8*np.std(base[62])
    np.testing.assert_allclose(new[0],texture[0],atol=1.e-5)


def test_band_limit_constrains_specular_feedback_and_dark_pigment():
    from scripts.pigment import bound_delta
    x=np.linspace(-.71,.71,50)
    offset=np.c_[x*1.6,x*.87,x*1.1]
    corrected=bound_delta(offset,np.full_like(x,.24),np.full_like(x,.06))
    assert max(abs(corrected.mean(1)))<=.240001
    assert np.all(np.abs(corrected-corrected.mean(1,keepdims=True))<=.060001)
    assert abs((corrected-offset)[abs(x)<.046]).max()<.006


def test_reestimate_response_from_actual_camera_without_imposing_a_fixed_gamma():
    from scripts.pigment import camera_update
    from scripts.local_fit import simulate
    rng=np.random.default_rng(72)
    source=rng.uniform(.155,.793,(80,130,3)).astype('f')
    observed=simulate(source,.103,.736)
    now=simulate(source,.16,.85)
    observed[:10]=.985
    valid=np.ones(observed.shape[:2])
    valid[:10]=0.
    expect,cam,fit=camera_update(observed,now,dict(gamma=.85,exposure=.16),valid,.999)
    assert abs(cam['gamma']-.736)<.002 and abs(cam['exposure']-.103)<.002
    assert np.mean(np.abs(expect[11:]-observed[11:]))<.002
