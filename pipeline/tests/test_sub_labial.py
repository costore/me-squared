"""Scattered pigment and thin whisker controls in a shared calibrated support."""
import numpy as np
import pytest
from scripts import sub_labial as s


def test_weakly_observed_area_requires_a_nearby_measured_follicle():
    roots=np.array([[0.,-47.,108.],[10.,-50.,106.]])
    p=np.array([[0.,-47.,108.],[10.,-48.,106.],[0.,-28.,111.],[10.,-48.,85.],
                [-16.,-55.,108.],[0.,-65.,107.]])
    w=s.nearby(p,roots)
    assert 0.<w[1]<w[0]==1.
    assert np.all(w[2:]==0.)
    with pytest.raises(ValueError): s.nearby(p,roots[:0])


def test_field_is_a_low_frequency_mixture_without_a_pixel_basis():
    xy=np.array([[0.,45.],[-28.,65.],[28.,65.],[0.,-3.],[112.,56.],[1.,166.]])
    w,b=s.mixture(xy)
    assert np.all(w[:3]>.65) and not np.any(w[3:])
    assert b.shape==(6,len(s.OPT['sites']))
    np.testing.assert_allclose(b.sum(-1),1.,atol=1.e-5)
    assert not np.allclose(b[1],b[2])
    assert np.all(b>=0.)


def test_attenuation_preserves_every_excluded_sample_and_global_chroma_limits():
    xy=np.array([[0.,45.],[-28.,65.],[28.,65.],[0.,-3.],[112.,56.],[1.,166.]])
    w,b=s.mixture(xy)
    values=np.full((len(xy),3),.4,'f')
    amounts=np.tile([.8,.3],(b.shape[1],1))
    after=s.tint(values,w,b,amounts)
    np.testing.assert_array_equal(after[w==0.],values[w==0.])
    assert .7<after[0,1]/values[0,1]<.97
    assert after[0,1]<after[0,0]<values[0,0]
    with pytest.raises(ValueError):s.tint(values,w,b,amounts*3.)


def test_fibre_control_is_bounded_and_gates_monotonically():
    pts=np.array([[0.,20.],[0.,56.],[90.,57.],[-2.,116.],[3.,9.]])
    w=s.tuft(pts)
    assert (0.<=w).all() and (w<=1.).all()
    assert w[1]>.98 and w[0]<w[1] and not w[2:].any()


def test_projection_region_holds_disjoint_patches_and_avoids_lips():
    v=dict(ann={'lip_lower':[[132,73],[228,102],[360,73]]},row={'face_width_px':710.},
           rgb=np.zeros((344,622,3),'u1'))
    box,xy,w,held=s.footprint(v)
    a,b,c,d=box
    assert np.array_equal(xy[102-b,246-a],[0,0])
    assert w[100-b,262-a]==0. and w[184-b,246-a]==1.
    assert np.all(w[:18]==0.) and np.all(w[-18:]==0.)
    assert .14<np.average(held,weights=w)<.26
    assert w.shape==(d-b,c-a)


def test_moved_surface_positions_are_mapped_to_registered_uv_and_no_other_texels_change(tmp_path):
    import cv2 as cv
    from scripts.common import digest
    rgb=np.full((40,40,3),24362,'u2')
    rgb[:,6:10,0]=41094
    src=tmp_path/'initial.png'
    cv.imwrite(str(src),rgb)
    sites=dict(y=np.array([3,11]),x=np.array([8,31]),w=np.ones(2),b=np.eye(2),
               dst=np.array([127]),src=np.array([128]))
    levels=np.full((2,2),.63)
    dest=tmp_path/'change'
    proof=s.texture(src,dest,sites,levels)
    path=dest/'albedo.png'
    assert digest(path)==proof['sha'] and proof['source']==digest(src)
    assert proof==s.texture(src,dest,sites,levels)
    result=cv.imread(str(path),-1)
    assert np.count_nonzero(np.any(result!=rgb,axis=2))==3
    np.testing.assert_array_equal(result[3,7],result[3,8])
    assert result[3,8,0]/rgb[3,8,0]<result[3,8,2]/rgb[3,8,2]
    with pytest.raises(ValueError):s.texture(src,dest,sites,levels*.5)


def test_protocol_is_compatible_with_existing_groom_and_surface():
    class Camera:
        def project(self,p):
            z=p[...,:2].copy()
            z[...,1]=142.+(z[...,1]+50.)*3.
            z[...,0]=232.+z[...,0]
            return z
    class Surface:
        def distance(self,p):
            return p[...,2]-108.,np.broadcast_to([0.,0.,1.],p.shape).copy()
    p=np.zeros((3,11,3),'f')
    p[:,:,0]=np.array([-4.,6.,154.])[:,None]
    p[:,:,1]=np.linspace(-50.,-48.,11)
    p[:,:,2]=np.linspace(107.95,108.37,11)
    view=dict(ann={'lip_lower':[[122,73],[228,102],[342,73]]},row={'face_width_px':710.})
    ctx=dict(cam=Camera(),surface=Surface(),p=p,r=np.full((3,11),.034,'f'),c=np.full(3,.014,'f'))
    for amount in [k[-1] for k in s.OPT['probes']]:
        q,r,c,proof=s.curve(ctx,view,amount)
        np.testing.assert_array_equal(q[:,0],p[:,0])
        np.testing.assert_array_equal(q[2],p[2])
        if amount>0.:
            assert proof['active']==2 and r[0,0]<.034 and q[0,-1,2]>108.04


def charts():
    grid=np.mgrid[0:115,0:140]
    y,x=grid
    flat=np.stack([x-70,y+7],-1)
    w=s.mixture(flat.reshape(-1,2))[0].reshape(x.shape).astype('f')
    held=((x//8)+2*(y//8))%5==2
    baseline=np.full(x.shape+(3,),.41,'f')
    u=w[...,None]*np.array([.07,.07,.07])
    v=w[...,None]*np.array([.004,.051,.084])
    h=w[...,None]*(.013*np.cos(.63*x+y))[...,None]
    plates=np.array([baseline-u*a-v*b+h*c for a,b,c in s.OPT['probes']])
    goal=baseline-.46*u-.38*v+.6*h
    return goal,plates,flat,w,held


def test_masked_joint_recovery_predicts_a_plausible_low_frequency_field():
    goal,plates,xy,w,h=charts()
    x,report=s.fit(goal,plates,w*(~h),xy,.6,1.)
    assert x.shape==(len(s.OPT['sites']),2)
    np.testing.assert_allclose(x.mean(0),[.46,.38],atol=.055)
    assert report['predicted']<report['initial']*.24
    other=goal.copy()
    other[h]=.1
    plates[:,h]=.9
    check,_=s.fit(other,plates,w*(~h),xy,.6,1.)
    np.testing.assert_allclose(x,check,atol=1.e-7)
    with pytest.raises(ValueError): s.fit(goal,plates[:2],w,xy,.6,1.)


def test_reject_chroma_gains_obtained_by_erasing_local_detail():
    goal,plates,xy,w,h=charts()
    before=s.metrics(goal,plates[0],w,h,1.)
    perfect=s.metrics(goal,goal,w,h,1.)
    assert s.pass_pair(before,perfect)
    assert not s.pass_pair(perfect,perfect)
    erased=dict(perfect,held=dict(perfect['held'],detail=.99))
    assert not s.pass_pair(before,erased)
    different=goal.copy()
    different[h]=.99
    assert before['fit']==s.metrics(different,plates[0],w,h,1.)['fit']


def test_candidate_selection_is_blind_and_repeats_must_retain_original_support():
    goal,plates,xy,w,h=charts()
    rgb=plates[0]
    clean=s.metrics(goal,goal,w,h,1.)
    base=s.metrics(goal,rgb,w,h,1.)
    rows=[base,dict(fit=clean['fit'],held=base['held']),s.metrics(goal,.1*rgb+.9*goal,w,h,1.)]
    proof=s.decision(rows)
    assert proof['index']==1 and not proof['retained']
    levels,m=s.recipes(goal,plates,xy,w,h,1.)
    altered=goal.copy()
    altered[h]=.44
    other,_=s.recipes(altered,plates,xy,w,h,1.)
    assert len(levels)==len(s.OPT['recipes'])
    assert np.max(levels[0][0])==0 and levels[0][1]==0
    for (x,t),(y,z) in zip(levels,other):
        np.testing.assert_array_equal(x,y)
        assert t==z


def test_new_tip_pass_keeps_the_root_shaft_and_the_dense_soul_patch():
    p=np.zeros((4,11,3),'f')
    p[:,:,0]=np.linspace(0.,2.45,11)
    p[:,:,1]=np.linspace(.3,.8,11)
    p[:,:,2]=np.linspace(108.,108.4,11)
    r=np.tile(np.linspace(.045,.012,11),(len(p),1)).astype('f')
    xy=np.zeros((len(p),11,2))
    xy[:,:,1]=np.array([15.,55.,60.,134.])[:,None]
    xy[2,:,0]=122.
    n=np.tile([0.,0.,1.],(4,1))
    old=p.copy(),r.copy()
    q,width,active=s.tip_profile(p,r,n,xy,1.,dict(begin=32.,rise=16.,diameter=.57,span=.28,fair=.9))
    for i,x in enumerate((p,r)):
        np.testing.assert_array_equal(x,old[i])
    np.testing.assert_array_equal(active,np.array([False,True,False,False]))
    np.testing.assert_array_equal(q[~active],p[~active])
    np.testing.assert_array_equal(width[~active],r[~active])
    np.testing.assert_array_equal(q[:,:3],p[:,:3])
    np.testing.assert_array_equal(width[:,:3],r[:,:3])
    np.testing.assert_allclose(q[:,:,2],p[:,:,2])
    assert 1.6<q[1,-1,0]<2.1 and .28<width[1,-1]/r[1,-1]<.55
    assert np.all(np.diff(q[1,:,0])>0.)
