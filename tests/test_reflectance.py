import numpy as np


def test_reprojection_samples_islands_not_mesh_indices():
    from scripts.reflectance import render_uv
    from scripts.camera import Camera
    cam=Camera(64,64,[0.,0.,0.,0.,0.,200.,300.])
    p=np.array([[-16.,-16.,0],[16.,-16.,0],[16.,16.,0],[-16.,16.,0]])
    q=np.array([[0,1,2,3]])
    atlas=np.asarray([[[0.,0.],[1.,0.],[1.,1.],[0.,1.]]])
    y,x=np.mgrid[:32,:32]
    texture=np.stack([x/31,y/31],2).astype('f')
    screen,pix=render_uv(p,q,atlas,cam,texture)
    np.testing.assert_allclose(screen[32,32],[.5,.5],atol=.025)
    assert screen[18,15,0]<.25 and screen[18,15,1]<.25
    assert pix[25,26] and not pix[3,4]


def test_broad_shading_suppression_keeps_local_pigment_without_frame_edges():
    from scripts.reflectance import recover
    w=320
    y,x=np.mgrid[:160,:w]
    expected=np.ones((*x.shape,3),'f')*[.62,.32,.17]
    expected[94:102,208:215]*=.55
    light=np.exp(.61*np.sin(x/28.))[:,:,None]
    pigments=expected.copy()
    pigments[60:67,:,:]=.01
    ok=np.ones_like(x,'f')
    ok[55:72,:]=0.
    offset,high=recover((pigments*light).astype('f'),pigments.astype('f'),
                  ok,ok,1.)
    assert np.max(np.abs(offset[60:67]))<.04
    assert np.std(offset[10:38])<.03
    assert np.mean(offset[95:101,209:214]+high[95:101,209:214,None])<-.21
    assert np.max(np.abs(high[60:67]))<.003


def test_local_update_protects_opaque_accessories_and_linear_color_bounds():
    from scripts.reflectance import spectrally_bounded,spatial_correction
    a=np.zeros((132,170,3),'f')+.56
    b=a.copy()
    b[:,:64]=[.42,.54,.43]
    b[44:50,:,0]=.0
    trust=np.ones(a.shape[:2],'f')
    trust[40:53,:]=0.
    step=spatial_correction(a,b,trust,1.,.0)
    assert step[60,40,0]>.12 and step[60,40,2]>.08
    assert np.max(np.abs(step[40:53,:]))==0.
    # No coloured ghost from the frame exclusion.
    assert np.max(np.abs(step[37:55,135:160]))<.004
    base=a[:5,0]
    over=spectrally_bounded(base,base,np.ones_like(base)*20.,np.zeros(5),.39,.13)
    np.testing.assert_allclose(np.log(over/base),.39,atol=1.e-4)
    chroma=spectrally_bounded(base,base,np.tile([.9,-.9,0],(5,1)),np.zeros(5),.39,.13)
    assert np.max(abs(np.log(chroma/base)))<=.131
