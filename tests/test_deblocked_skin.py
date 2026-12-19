import numpy as np
from scripts.deblocked_skin import albedo_response, change, diagnostic, retain, OPT


def test_gains_for_material_follow_a_log_derivative_in_recovered_camera_space():
    units=np.array([.1,.2,.3],dtype='f')
    k=np.zeros((42,49,3,8),'f')
    k[:,:,:,:3]=np.diag(.52*units)
    dy=albedo_response(k,units)
    np.testing.assert_allclose(dy,.52,atol=1.e-6)
    assert not albedo_response(-k,units).any()


def test_local_suppression_preserves_mean_pigment_and_avoids_occluded_texels():
    y,x=np.indices((96,128))
    rng=np.random.default_rng(13)
    control=(.51+.053*np.sin(.186*x)+.022*((x//8+y//8)%2)+.015*rng.normal(size=x.shape)).astype('f')
    reference=control.copy()
    guide=reference-.019*((x//8+y//8)%2)+.0095
    weight=np.ones_like(reference)
    weight[:21]=0.
    weight[:,90:]=0.
    scale,report=change(reference,guide,control,weight,np.full_like(weight,.37),1.,.66,OPT)
    assert np.max(abs(scale))<OPT['max_log']+.00001
    assert not scale[:21].any() and not scale[:,90:].any()
    assert .0002<scale.std() and abs(scale.mean())<.0006
    assert report['affected']>500


def test_true_render_preserves_the_observed_crease_while_reducing_the_encoded_grid():
    y,x=np.indices((200,230))
    rng=np.random.default_rng(73022)
    guide=(.5-.064*np.exp(-((y-78)/3.)**2)+.019*rng.normal(size=x.shape)).astype('f')
    source=guide+.013*((x//8+y//8)%2-.5)
    mask=np.ones_like(source)
    initial=diagnostic(source,guide,source,mask,1.)
    corrected=diagnostic(source,guide,.57*source+.43*guide,mask,1.)
    blurred=diagnostic(source,guide,.501+.36*(guide-.5),mask,1.)
    assert retain(initial,corrected,OPT)
    assert not retain(initial,blurred,OPT)
    assert not retain(initial,initial,OPT)
