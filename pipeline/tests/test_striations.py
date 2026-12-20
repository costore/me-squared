import numpy as np
import pytest


def scene():
    y,x=np.mgrid[:135,:224].astype('f')
    skin=np.stack([.63-.0003*y,.343+.00007*y,.249+.00024*y],2)
    mask=((abs(x-112)<101)&(abs(y-67)<47)).astype('f')
    seam=67-2.*np.cos(np.arange(224,dtype='f')/25.)
    return x,y,skin,mask,seam


def test_dark_and_light_bands_normal_to_lip_are_detected_but_not_the_gap():
    from scripts.striations import evidence
    x,y,skin,area,seam=scene()
    bands=np.sin((x+y*.23)*1.01)
    img=skin*(1.+.16*bands[:,:,None])*(1.-.53*(abs(y-seam)<1.6)[:,:,None])
    field,conf=evidence(img,area,seam,1.)
    central=(abs(y-seam)>14)&(abs(y-67)<35)&(abs(x-112)<90)
    assert np.corrcoef(field[central],bands[central])[0,1]>.96
    assert np.median(conf[central])>.58
    assert np.max(abs(field[abs(y-seam)<4.2]))==0.
    assert np.max(abs(field[area==0]))==0.


def test_horizontal_shadows_and_broad_variation_are_not_cut_into_the_lip():
    from scripts.striations import evidence
    x,y,skin,area,seam=scene()
    img=skin*(1.+.15*np.cos(y*.84)[:,:,None]+.2*np.cos(x*.018)[:,:,None])
    field,w=evidence(img,area,seam,1.)
    assert np.max(w)<.025
    assert np.max(abs(field))<.001


def test_noise_unsupported_by_colour_channels_is_suppressed():
    from scripts.striations import evidence
    x,y,skin,area,seam=scene()
    bands=np.sin((x-y*.27)*1.08)
    field,w=evidence(skin*(1.+.12*bands[:,:,None]*[1.,-1.,.8]),area,seam,1.)
    assert w.mean()<.013


def test_offset_never_reaches_facing_lip_or_interior():
    from scripts.striations import lift
    xy=np.array([[50,24],[50,24],[49,28],[50,26],[50,26]],'f')
    v=np.array([[0,-26,108],[0,-26,105],[0,-26,107],[0,-28,106],[0,-26,71]],'f')
    dot=np.array([1.,.91,-.22,.02,.91],'f')
    proposed=lift(v,dot,xy,np.ones((50,70),'f')*.2,.022,.051)
    assert .019<proposed[0]<.022 and proposed[1]>.018
    assert np.max(abs(proposed[2:]))<1.e-6


def test_metric_penalizes_blur_or_unrelated_stripes():
    from scripts.striations import assess
    from scripts.regions import blur
    x,y,skin,area,seam=scene()
    target=skin*(1.+.09*np.sin(x*.93)[:,:,None])
    evidence=assess(target,[target,blur(target,1.9),np.roll(target,3,1)],area,seam,1.)
    assert evidence[0]['rms']<1.e-5
    assert evidence[1]['rms']>.004 and evidence[2]['rms']>evidence[1]['rms']
    assert evidence[0]['correlation']>.99 and evidence[2]['correlation']<-.65


def test_weak_real_striae_on_a_dark_to_light_lip_roll():
    from scripts.striations import evidence
    x,y,skin,area,seam=scene()
    bands=np.sin((x+y*.14)*1.45)
    img=skin*(1+.039*bands-.36*np.tanh((y-88)/8.))[:,:,None]
    field,conf=evidence(img,area,seam,1.)
    active=(abs(y-88)<5)&(abs(x-112)<90)
    assert np.median(conf[active])>.36
    assert np.corrcoef(field[active],bands[active])[0,1]>.94


def test_camera_rejects_an_occluded_back_surface_even_with_a_front_normal():
    from scripts.striations import visibility
    xy=np.array([[9,9],[25,9],[25,24],[9,24],[11,11],[23,11],[23,22],[11,22]],'f')
    q=np.arange(8,dtype='i').reshape(2,4)
    depth=np.repeat([410.,411.],4)
    w=visibility(xy,depth,q,(32,33),1.)
    assert np.all(w[:4]==1.) and np.all(w[4:]==0.)
