import numpy as np
import cv2 as cv


def test_guides_follow_observed_slanted_fibres_without_promoting_dark_reflections():
    from scripts.groom_evidence import ridge,trace
    image=np.ones((190,260),'f')*.61
    cv.line(image,(12,10),(240,10),.0,5)
    for offset in range(40,192,9):
        cv.line(image,(offset,128),(offset+35,86),.15,1)
    allowed=np.zeros_like(image)
    allowed[79:139,24:240]=1.
    prob,field,coh=ridge(image,allowed,1.)
    assert prob[:18].max()==0 and prob[82:132].max()>.02
    starts=np.array([[40+9*i+17,107] for i in range(15)],'f')
    expected=np.array([[.64,-.77]]*len(starts))
    guided=trace(starts,expected,np.ones(15)*31.,field,coh,
                  np.random.default_rng(47),.04)
    displ=guided[:,-1]-guided[:,0]
    assert np.mean(np.linalg.norm(displ,axis=1))>26.
    assert (np.mean(displ*expected,axis=0)>10.).all()
    assert np.max(abs(guided[:,len(guided[0])//2]-starts))<1.e-3


def test_growth_from_surface_has_buried_root_and_tapered_tips():
    from scripts.groom_evidence import attach
    from scripts.camera import Camera
    cam=Camera(325,245,[0,0,0,0,0,420,1750])
    n=np.zeros((245,325,3),'f')
    n[:,:,2]=1.
    line=np.stack([np.linspace(109,144,11),np.linspace(187,166,11)],1)[None,:]
    pos,r=attach(line,cam,np.ones((245,325),'f')*420.,n,np.random.default_rng(99),.042)
    assert pos.shape==(1,11,3) and -.25<pos[0,0,2]<-.025
    assert pos[0,-1,2]>0. and r[0,-1]<.56*r[0,0] and r.min()>0.


def test_optical_rotation_preserves_hair_length_and_root():
    from scripts.groom_evidence import steer
    from scripts.camera import Camera
    cam=Camera(320,480,[.05,.03,.05,0,0,412.,800.])
    rng=np.random.default_rng(1)
    v=rng.normal(size=(7,11,3))
    old=np.linalg.norm(np.diff(v,axis=1),axis=2)
    w=steer(v,cam,np.linspace(-.55,.61,len(v)))
    np.testing.assert_allclose(old,np.linalg.norm(np.diff(w,axis=1),axis=2),atol=1e-6)
    np.testing.assert_allclose(w[:,0],v[:,0])


def test_different_strand_resolutions_merge_with_intact_roots_and_ends():
    from scripts.groom_evidence import retime
    rng=np.random.default_rng(585)
    v=rng.normal(size=(17,5,3))
    r=rng.uniform(size=(17,5))
    p,rad=retime(v,r,11)
    np.testing.assert_allclose(p[:,[0,-1]],v[:,[0,-1]])
    np.testing.assert_allclose(rad[:,[0,-1]],r[:,[0,-1]])
    assert rad.min()>0 and p.shape==(17,11,3)
