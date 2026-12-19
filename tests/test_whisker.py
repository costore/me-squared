import numpy as np


def test_axial_registration_finds_asymmetry_ignores_constant_pigment():
    from scripts.whisker import offset
    x=np.arange(141.)
    model=np.exp(-((x-80.)/15.)**2)
    ref=1.8*np.exp(-((x-68.)/15.)**2)+3.4
    dy,confidence=offset(model,ref,18)
    assert abs(dy+12.)<1.0 and confidence>.95
    assert offset(model,np.ones_like(x),15)==(0.,0.)


def test_reprojected_hairs_have_embedded_roots_and_emerge_in_front():
    from scripts.whisker import retarget
    from scripts.camera import Camera
    cam=Camera(256,256,[0.,0.,0.,0.,0.,400.,1600.])
    depth=np.full((256,256),332.,'f')
    t=np.linspace(0.,1.,11)
    u=np.stack([132.-7*t,152.+t*13],1)[None]
    rows=np.concatenate([u,u-14])
    p=cam.unproject(rows,np.broadcast_to(332.1-t,rows.shape[:2]))
    target=rows.copy()
    target[0,:,1]-=6
    chance=np.array([1.,0.])
    mask=np.zeros((256,256,3),'f')
    mask[:,:,2]=1.
    result,stats=retarget(p,target,chance,cam,depth,mask)
    np.testing.assert_allclose(result[1],p[1],atol=1.e-5)
    assert abs(cam.project(result[0,0])[1]-146.)<.15
    assert cam.depth(result[0,0])>332. and cam.depth(result[0,-1])<331.75
    assert stats['moved']==1


def test_silver_scatter_favours_visible_white_lines_and_preserves_unseen():
    from scripts.whisker import pale
    im=np.full((121,121),.32,dtype='f')
    im[10:100,14:17]=.78
    xy=np.array([[[x,y] for y in np.linspace(17,94,11)] for x in [15,39,15]])
    answer=pale(xy,im,1.,np.array([1.,1.,0.]),.09)
    assert answer[0]>.75 and answer[1]<.1 and answer[2]==0.
