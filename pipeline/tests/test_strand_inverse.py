import numpy as np


def positions(n=24):
    rng=np.random.default_rng(81034)
    co=rng.uniform([6,8],[104,87],(n,2))
    t=np.linspace(0.,1.,19)
    shift=np.stack([.7*np.sin(t*3.7),t*6.],1)
    return co[:,None,:]+shift[None],np.ones((n,len(t)))*.44,t


def test_cubic_footprint_conserves_opacity_and_centroid():
    from scripts.strand_inverse import splat
    p,m,_=positions()
    img=splat(p,m,100,112)
    y,x=np.indices(img.shape)
    assert np.isclose(img.sum(),m.sum(),rtol=2.e-6)
    for k,a in enumerate([x,y]):
        assert abs(np.average(p[:,:,k],weights=m)-np.average(a,weights=img))<.0002


def test_opacity_and_spatial_gradient_agree_with_central_difference():
    from scripts.strand_inverse import splat,backward
    p,m,_=positions()
    grid=np.random.default_rng(321).normal(0.,1.,(100,112))
    a,b=backward(p,m,grid)
    for i in [0,1,2,3,6]:
        for channel in [0,1,2]:
            grad=a[i,7,channel] if channel<2 else b[i,7]
            def examine(step):
                x,w=p.copy(),m.copy()
                if channel<2:
                    x[i,7,channel]+=step
                else:
                    w[i,7]+=step
                return np.sum(splat(x,w,100,112)*grid)
            h=.00001
            assert np.isclose((examine(h)-examine(-h))/(2*h),grad,rtol=.00025,atol=1.e-6)


def test_curve_controls_preserve_zero_and_have_an_exact_adjoint():
    from scripts.strand_inverse import move,adjoint
    p,w,t=positions()
    rng=np.random.default_rng(143)
    a,b=move(p,w,t,np.zeros((len(p),7)))
    assert np.allclose(a,p) and np.allclose(b,w)
    x=rng.normal(0.,.15,(len(p),7))
    u,v=rng.normal(size=p.shape),rng.normal(size=w.shape)
    d=adjoint(t,w,u,v)
    a,b=move(p,w,t,x)
    assert abs(np.sum((a-p)*u)+np.sum((b-w)*v)-np.sum(d*x))<.0001


def test_synthetic_relocation_improves_unseen_cells_and_recovers_offset():
    from scripts.strand_inverse import improve,splat
    p,w,t=positions(24)
    target=p+[.85,-.33]
    old=splat(p,w,100,112)
    truth=splat(target,w,100,112)
    y,x=np.indices(old.shape)
    train=((x+2*y)%5!=1)
    opt=dict(pressure=.002,robust=.125,iterations=46,grid=[0.,1.5,3.],weight=[1.,.49,.24],
             limits=[1.74,1.95,.77,.31],penalty=[1.,1.,1.7,1.7,3.,3.,2.],drag=.0019)
    d,info=improve(p,w,t,np.ones(len(p)),truth-old,train.astype('f'),[1.,0.,0.],opt)
    assert np.median(d[:,0])>.53
    assert info['new_mae']<.13*info['old_mae']
    assert info['new_held_mae']<.28*info['old_held_mae']


def test_catmull_quadrature_gives_projected_area_and_zero_weight_for_invisible_strands():
    from scripts.strand_inverse import quadrature
    p=np.zeros((5,4,2))
    p[:,:,0]=np.linspace(11.,20.,4)
    p[:,:,1]=np.arange(5)[:,None]
    w=np.ones(p.shape[:2])*.45
    mask=np.ones(p.shape[:2])
    mask[2]=0.
    x,a,t=quadrature(p,w,mask,13)
    assert np.allclose(a.sum(1),[4.05,4.05,0.,4.05,4.05],atol=1.e-4)
    assert np.all(np.diff(x[:,:,0])>0) and t[0]>0 and t[-1]<1.


def test_blurred_coverage_sensitivity_is_fitted_from_rendered_optical_depth():
    from scripts.strand_inverse import splat,apply,measure
    p,m,t=positions(133)
    base=splat(p,m,100,112)
    exact=apply(base,[.17,.126,.241],1.)
    active=np.ones_like(base)
    measured,validation=measure(base,exact,active,1.)
    assert np.allclose(measured,[.17,.126,.241],atol=.029)
    assert validation['error_ratio']<.071


def test_bounded_root_motion_preserves_camera_landing_and_tangent_surface():
    from scripts.camera import Camera
    from scripts.strand_inverse import reproject
    cam=Camera(128,100,[0.,0.,0.,0.,0.,342.,614.])
    directions=np.array([[.15,.12,1.],[.03,-.34,1.],[.16,.03,1.]])
    directions/=np.linalg.norm(directions,axis=1,keepdims=True)
    t=np.linspace(0.,1.,5)
    p=np.stack([np.c_[np.linspace(i+.17,2.,5),t*2.,t*.91+80.] for i in [-4,0,4]])
    r=np.ones((len(p),5))*.032
    adjustment=np.array([[.41,.36,.32,.28,.014,-.12,.21]]*3)
    a,b=reproject(p,r,directions,cam,adjustment,.052)
    root=a[:,0]-p[:,0]
    assert np.max(abs(np.sum(root*directions,axis=1)))<.000075
    assert np.allclose(cam.project(a[:,0])-cam.project(p[:,0]),adjustment[:,:2],atol=.00013)
    assert np.allclose(b/r,1.21,atol=.0001)


def test_goal_ignores_test_tiles_and_preserves_the_trusted_mean_colour():
    from scripts.strand_inverse import desired
    x,y=np.indices((128,166))
    source=.46+.048*np.sin(y)
    current=.41-.049*np.cos(y)
    hidden=(x//4+2*(y//5))%7==1
    a=desired(source,current,np.float32(~hidden),1.,.28)
    changed1=source.copy()
    changed2=current.copy()
    changed1[hidden]=.94
    changed2[hidden]=.01
    b=desired(changed1,changed2,np.float32(~hidden),1.,.28)
    assert np.allclose(a[~hidden],b[~hidden],atol=1.e-5)
    assert -.068<a[~hidden].mean()<-.017 and np.std(a[~hidden])>.07


def test_combined_score_penalises_only_clumping_and_crop_colour_worsening():
    from scripts.finesse import performance
    y,x=np.indices((88,120),dtype='f')
    mask=np.ones_like(y)
    img=.51+.094*np.sin(x*1.77+.42*y)+.04*np.sin(x*.33)
    a=performance(img,img,mask,1.)
    b=performance(img,.7*img+.08,mask,1.)
    c=performance(img,.64*np.ones_like(img),mask,1.)
    assert c['score']>b['score']>a['score'] and a['score']<.001
