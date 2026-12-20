import numpy as np
from scripts.stroma import stroma, surface, limbal, match, SETTINGS


def model():
    return dict(radius=15.14,iris=5.29,pupil=2.082,iris_linear=[.032,.017,.009])


def test_iris_is_reproducible_and_aperiodic_in_angle_and_depth():
    target=model()
    color,relief=stroma(target,512,72)
    assert color.shape==(512,512,3) and relief.shape==(512,512)
    assert np.all(np.isfinite(color)) and np.min(color)>0 and np.max(color)<.425
    np.testing.assert_equal(relief,stroma(target,512,72)[1])
    assert np.max(abs(relief-stroma(target,512,73)[1]))>.027
    h=np.linspace(-1.,1.,512)
    rho=np.hypot(h[:,None],h[None,:])
    mask=(rho>.45)&(rho<.914)
    assert np.std(relief[mask])>.008
    assert np.max(abs(relief))<.121
    assert np.mean(color[mask,0])>np.mean(color[mask,1])>np.mean(color[mask,2])


def test_surface_has_uv_and_clearance_at_both_radial_seams():
    target=model()
    _,relief=stroma(target,512,8241)
    attr,report=surface(target,relief,38,193)
    assert attr['v'].shape==(38*193,3)
    assert attr['q'].shape==(37*193,4)
    assert attr['uv'].shape==(37*193,4,2)
    f=attr['v'][attr['q']]
    assert np.min(np.cross(f[:,1]-f[:,0],f[:,2]-f[:,0])[:,2])>0
    assert report['pupil_clearance_mm']>.03
    assert report['cap_clearance_mm']>.04
    assert report['sclera_clearance_mm']>.011
    assert report['annular_energy_fraction']<.72
    assert np.max(attr['uv'])<=1.00001 and np.min(attr['uv'])>=-.00001


def test_limbal_correction_preserves_vessels_and_does_not_change_far_side():
    source=np.full((256,256,3),.28,'f')
    source[:,181:183,1:]*=.57
    img=limbal(model(),source,SETTINGS['sclera'])
    assert img[128,177,1]>source[128,177,1]*1.21
    assert img[128,181,1]<img[128,183,1]*.84
    assert np.allclose(img[0,0],source[0,0])
    assert np.isfinite(img).all() and np.max(img)<=.94


def test_iris_quality_penalizes_hue_and_dark_limbus_even_after_a_global_tone_match():
    y,x=np.ogrid[:60,:80]
    rho=np.hypot(x-40,y-30)
    plate=np.stack([(1.-np.exp(-(rho/25)**2))*.36]*3,2).astype('f')
    masks=[(rho>i)&(rho<=i+6) for i in [0,6,12,18,24,30]]
    assert match(plate,plate,masks)['loss']<1.e-10
    deep=np.where(((rho>15)&(rho<25))[:,:,None],.59,1.)
    changed=plate*deep
    changed+=plate.mean()-changed.mean()
    assert match(plate,changed,masks)['loss']>.016
    assert match(plate,plate*[1.,.8,1.4],masks)['loss']>.02
