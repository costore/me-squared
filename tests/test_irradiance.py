import numpy as np


def test_linear_response_matches_paired_measurement_at_previous_intensities():
    from scripts.irradiance import rebase
    rng=np.random.default_rng(191)
    stack=rng.uniform(.03,.12,(42,58,3,6)).astype('f')
    prior=rng.uniform(.13,.33,(6,3)).astype('f')
    fixed=rng.uniform(.0,.017,(42,58,3)).astype('f')
    base=fixed+np.einsum('hwci,ic->hwc',stack,prior)
    actual=base*1.054+.007
    a,b=rebase(fixed,stack,prior,actual)
    assert np.allclose(a+np.einsum('hwci,ic->hwc',b,prior),actual,atol=1.e-6)
    assert np.all(b>=0.)


def test_camera_tone_jacobian_matches_measurement():
    from scripts.irradiance import display
    a=np.geomspace(1.e-4,.82,127)
    for gamma in (.62,.76,1.):
        value,derivative=display(a,gamma,.12)
        numeric=(display(a+1.e-7,gamma,.12)[0]-display(a-1.e-7,gamma,.12)[0])*5.e6
        assert np.allclose(derivative,numeric,rtol=2.e-6)


def test_held_points_never_contribute_to_profile_fit():
    from scripts.irradiance import profiles
    rng=np.random.default_rng(827)
    weight=(rng.random((18,35))>.19).astype('d')
    diff=rng.normal(.0,.071,weight.shape)
    y,grad=profiles(diff,weight,np.linspace(-1,1,35))
    assert np.abs(grad[weight==0.]).max()==0.
    assert np.max(abs(grad.sum(1)))<1.e-9
    for k in range(3):
        direction=rng.uniform(-.24,.32,size=diff.shape)
        plus=profiles(diff+1.e-6*direction,weight,np.linspace(-1,1,35))[0]
        minus=profiles(diff-1.e-6*direction,weight,np.linspace(-1,1,35))[0]
        assert abs((plus-minus)*5.e5-(grad*direction).sum())<1.e-6


def test_spectrum_parameterization_limits_color_without_negative_radiance():
    from scripts.irradiance import spectrum
    a=np.array([[0.,.0,.0,.0],[.63,1.,-1.,.3],[.27,-.5,.2,1.]])
    power,gradient=spectrum(a,.23)
    assert np.all(power>=0.) and np.all(power[0]==0)
    direction=np.random.default_rng(5).normal(size=a.shape)
    g=gradient(direction[:,:3])
    def loss(p):
        return np.sum(spectrum(p,.23)[0]*direction[:,:3])
    assert abs((loss(a+direction*1.e-6)-loss(a-direction*1.e-6))*5.e5-(g*direction).sum())<1.e-7


def test_joint_fit_identifies_true_spectral_energies_and_gamma():
    from scripts.irradiance import solve,display
    rng=np.random.default_rng(206)
    n=1314
    a=rng.uniform(.0,.4,(n,3,3))
    fixed=rng.uniform(.006,.023,(n,3))
    lamps=np.array([[.2,.17,.27],[.29,.37,.26],[.21,.18,.29]])
    source=display(fixed+np.einsum('nci,ic->nc',a,lamps),.696,.01)[0]
    pack=dict(response=a,fixed=fixed,desired=source,pixel_weight=np.ones(n-350)/(n-350),
              profile_weight=np.ones((10,35)),u=np.linspace(-1,1,35))
    cfg=dict(ridge=.0,chroma=.0,range=.29,iterations=140,gamma_bounds=[.61,.80],
             gamma_penalty=.0,max_input=1.8)
    out=solve(pack,np.full((3,3),.24),dict(exposure=.01,gamma=.66),.645,cfg)
    assert abs(out['gamma']-.696)<.003
    assert np.max(abs(out['gains']-lamps))<.006
    assert out['final']<out['initial']*.008


def test_held_targets_cannot_leak_via_neighbor_filter():
    from scripts.irradiance import filtered
    rng=np.random.default_rng(466)
    im=rng.uniform(0.,1.,(52,64,3)).astype('f')
    mask=np.ones(im.shape[:2],'f')
    mask[17:29,9:34]=0.
    changed=im.copy()
    changed[mask==0]=.0
    assert np.allclose(filtered(im,1.29,mask),filtered(changed,1.29,mask))
