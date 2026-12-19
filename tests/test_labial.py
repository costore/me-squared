import numpy as np
import pytest
from scripts import labial as model


def test_fold_coordinate_follows_a_real_sagittal_contact_profile():
    x=np.linspace(-22.,22.,401)
    line=np.stack([x,-28.+.8*np.cos(.5*x),106.-.02*x*x],axis=1)
    p=line[::50]
    w=model.basis(p,line)
    assert w[4,0]>.94 and w[3,0]>.94
    high=model.basis(p+[0.,.62,2.22],line)
    assert high[4,0]<.19 and high[4,1]>.72
    assert np.all(model.basis(p+[0.,0.,-14.],line)==0.)
    assert np.all(model.basis(p+[0.,11.,0.],line)==0.)


def test_signed_response_reduces_line_error_without_growing_unmeasured_directions():
    rng=np.random.default_rng(373)
    a=rng.normal(0.,.02,size=(560,3,7))
    a[:,:,6]=0.
    target=np.einsum('ijk,k->ij',a,[.83,-.3,.6,.27,0.,.4,.5])
    row=model.optimize(a,target,np.ones(len(a)),np.ones(7)*.94,.014)
    assert abs(row[0]-.83)<.059
    assert abs(row[1]+.3)<.06
    assert abs(row[-1])<.001
    row=model.optimize(a,target*4.,np.ones(len(a)),np.ones(7)*.67,.009)
    assert np.max(np.abs(row))<=.670001
    assert row[1]<-.38


def test_no_global_colour_or_specular_shift_at_rest():
    w=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
    base=dict(albedo=np.ones((3,3))*.45,subsurface=np.ones(3)*.5,roughness=np.ones(3)*.41)
    plain=model.apply(base,w,np.zeros(len(model.OPT['controls'])))
    for key in base:
        assert np.allclose(plain[key],base[key],atol=.000002)
    active=model.apply(base,w,np.ones(len(model.OPT['controls']))*.37)
    assert active['albedo'][1,0]>active['albedo'][1,2]
    for key in base:
        assert np.allclose(active[key][0],base[key][0])
        assert np.all((0.<=active[key])&(active[key]<=1.))


def test_native_sampling_preserves_pixel_centres():
    raw=np.array([[[11.,18.],[16.,22.]]])
    assert np.allclose(model.zoom_coords(raw,[10,15,30,40],2),[[[2.5,6.5],[12.5,14.5]]])
    with pytest.raises(ValueError):
        model.zoom_coords(raw,[10,15,15,20],2)


def test_banded_score_responds_to_missing_red_at_fully_closed_contact():
    offsets=np.linspace(-6.,6.,25)
    target=np.ones((32,len(offsets),3))*.17
    wrong=target.copy()
    wrong[:,10:16,0]-=.074
    weight=np.ones(target.shape[:2])
    split=np.arange(32)%2==0
    actual=model.scores(target,wrong,weight,split,offsets)
    corrected=model.scores(target,target,weight,split,offsets)
    assert actual['held']==pytest.approx(.074*6./(3.*25.)) and actual['core_rgb_mae'][0]>9.
    assert actual['held']==actual['train']
    assert corrected['held']==corrected['core_rgb_mae'][0]==0.
