import numpy as np


def test_overexposure_clipping_and_weak_face_contrast_cost():
    from scripts.portraits import values,portrait_cost
    y,x=np.mgrid[:90,:90].astype('f')
    mask=x>22
    groups={k:mask for k in ['skin','forehead','cheek_left','cheek_right','eyes','lips']}
    im=np.repeat((.32+x*.0055)[...,None],3,2)
    clipped=values(np.ones_like(im),groups)
    dull=values(im*.2+.35,groups)
    good=values(im,groups)
    assert clipped['skin']['white']>.99 and clipped['skin']['black']==0
    assert good['skin']['range']>dull['skin']['range']
    assert portrait_cost(.71,clipped,good)>portrait_cost(.71,good,good)
    assert portrait_cost(.71,dull,good)>portrait_cost(.71,good,good)
    assert portrait_cost(.75,good,good)<portrait_cost(.60,good,good)


def test_response_update_keeps_camera_and_spectral_tints():
    from scripts.portraits import correct
    from scripts.common import ROOT,read
    config=read(ROOT/'configs/portraits.json')
    example=config['options'][1]
    output=correct(example,dict(skin=dict(median=95,range=125),forehead=dict(white=0),eyes=dict(median=12)),
                   dict(skin=dict(median=148,range=170),eyes=dict(median=32)),config['target'],1.)
    assert output['exposure']>example['exposure']
    assert output['lens']==example['lens']
    assert output['lights']['Softbox'][-1]==example['lights']['Softbox'][-1]
    assert output['lights']['Bounce'][2]>example['lights']['Bounce'][2]


def test_variation_cost_penalises_a_featureless_or_oversized_iris_reflection():
    from scripts.portraits import reflex,reflection_cost
    y,x=np.indices((91,150))
    inside=np.hypot(x-68,y-42)<32
    colors=np.zeros((*inside.shape,3),'f')+.06
    spot=colors.copy()
    spot[29:33,45:56]=.41
    large=colors.copy()
    large[np.hypot(x-58,y-37)<17]=.39
    target=reflex(spot,inside)
    no_spots=reflex(colors,inside)
    disk=reflex(large,inside)
    assert target['active']>.004 and target['cluster']<.073
    assert disk['active']>.16
    assert reflection_cost(disk,target)>reflection_cost(no_spots,target)>reflection_cost(target,target)


def test_iris_patch_selection_uses_the_actual_studio_pose_and_excludes_the_lids():
    from scripts.glare import aperture
    cam=dict(position_m=[0.,0.,0.],camera_matrix=np.eye(4).tolist(),
            lens_mm=36.,resolution=[600,400])
    a=np.linspace(0,2.*np.pi,60)
    iris=np.c_[.05*np.cos(a),.05*np.sin(a),-np.ones(len(a))*.46]
    border=np.array([[-.16,-.021,-.45],[-.16,.02,-.45],[.16,.02,-.45],[.16,-.021,-.45]])
    m=aperture(iris,border,cam)
    assert m.shape==(400,600) and m[200,300] and m[192,342]
    assert not m[160,300] and not m[191,410]


def test_iris_penalty_differentiates_a_large_reflection_from_one_small_glint():
    from scripts.glare import details
    y,x=np.indices((155,246))
    radius=np.hypot(y-83,x-119)
    mask=(radius<62.)&(abs(y-83)<34.)
    eye=np.ones((*mask.shape,3),'f')*.03
    eye[mask]=(.08,.044,.035)
    spot=eye.copy()
    spot[65:71,122:143]+=.51
    large=eye.copy()
    large[np.hypot(y-66,x-120)<19]+=.43
    assert details(large,mask)['cost']>details(eye,mask)['cost']>details(spot,mask)['cost']
