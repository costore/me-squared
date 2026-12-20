import numpy as np


def test_fit_camera_curve_accounting_for_tone_and_exposure():
    from scripts.local_fit import fit_response,simulate
    rgb=np.linspace(.05,.9,8000).reshape(40,200,1)*np.array([1.,.77,.51])
    y=simulate(rgb,.30,.913)
    y[:1,:]=.85
    ex,gm=fit_response(rgb,y,np.ones((40,200)))
    assert abs(ex-.30)<.026
    assert abs(gm-.913)<.008


def test_registered_residual_has_no_support_on_hidden_areas_or_dark_frames():
    from scripts.local_fit import spatial_residual
    a=np.full((260,360,3),.5,'f')
    b=a.copy()
    a[77:83,:,:]=.02
    b[130:160,196:250,:]=.35
    trust=np.ones_like(a[:,:,0])
    trust[70:90]=0.
    correction=spatial_residual(a,b,trust,1.)
    assert abs(correction[:97]).max()<.02
    assert correction[141:155,215:230].mean()>.31
    assert np.isfinite(correction).all()


def test_update_is_clamped_relative_to_clean_intrinsic_pass():
    from scripts.local_fit import limit_update
    base=np.full((20,3),.25)
    now=base.copy()
    for _ in range(40):
        now=limit_update(base,now,np.repeat([[1.,-1.,-.27]],20,axis=0),np.ones(20))
    assert now.max()<base.max()*2 and now.min()>base.min()*.39


def test_feedback_protects_cast_shadow_and_does_not_oversharpen_dermis():
    from scripts.local_fit import clean_feedback
    y,x=np.mgrid[:120,:208]
    rings=np.cos(x*1.8+y*.3)
    rgb=np.stack([rings]*3,2).astype('f')*.07+.41
    skin=np.full_like(rgb,.41)
    trust=np.ones_like(rings,'f')
    trust[40:58,:]=0.
    rejected=np.zeros_like(trust)
    rejected[:,88:140]=1.
    uv=clean_feedback(skin,rgb,trust,rejected,1.)
    assert (abs(uv[:,92:130,:])<1.e-6).all()
    assert (abs(uv[40:58])<1.e-6).all()
    assert np.std(uv[65:100,15:65,0])<.018
    new=clean_feedback(rgb,skin,trust,rejected,1.)
    assert np.std(new[65:100,15:65,0])>.04
