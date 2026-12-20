import numpy as np


def test_directional_difference_has_sign_and_ignores_orientation():
    from scripts.shear import change_angle
    angles=[12.,59.,81.,108.,-41.]
    targets=[21.,52.,-84.,-77.,142.]
    def pair(x):
        t=2.*np.deg2rad(x)
        return np.c_[np.cos(t),np.sin(t)]
    change,weight=change_angle(pair(angles),pair(targets))
    assert np.allclose(np.rad2deg(change),[9.,-7.,15.,-5.,3.])
    assert np.allclose(weight,1.)
    change,weight=change_angle(pair(angles)*0.,pair(targets))
    assert not np.any(weight)


def test_bend_about_roots_preserves_camera_depth_and_projected_length():
    from scripts.camera import Camera
    from scripts.shear import rotate
    cam=Camera(1280,1707,[.15,.04,-.01,8.,1.,380.,1670.])
    pos=np.random.default_rng(19).normal(size=(120,4,3))
    pos[:,0,2]+=12.
    change=np.deg2rad(np.linspace(-23.,32.,len(pos)))
    moved=rotate(pos,cam,change)
    assert np.allclose(moved[:,0],pos[:,0])
    assert np.allclose(cam.depth(pos),cam.depth(moved))
    def tangent(p):
        s=cam.project(p)
        return s[:,-1]-s[:,0]
    u=tangent(pos)
    v=tangent(moved)
    assert np.allclose((u*v).sum(1),(u*u).sum(1)*np.cos(change))
    assert np.allclose(u[:,0]*v[:,1]-u[:,1]*v[:,0],(u*u).sum(1)*np.sin(change))


def test_pooled_director_avoids_double_rotations_when_render_matches_source():
    from scripts.shear import pooled
    y,x=np.mgrid[:235,:350]
    im=(.48+.3*np.sin((x*.57-y*.33)*1.53)).astype('f')
    weight=np.ones_like(im)
    weight[:,:110]=0.
    a=pooled(im,weight,1.)
    assert a.shape==(235,350,2)
    assert np.max(np.abs(a[:,:80]))<.001
    t=.5*np.arctan2(*a[116,260][::-1])
    assert abs(np.rad2deg(t)-60.)<2. and np.linalg.norm(a[116,260])>.86


def test_calibrating_width_is_conservative_preserves_hidden_roots():
    from scripts.shear import required
    src=np.full((110,124),.25,'f')
    current=src.copy()
    current[:,:53]=.38
    current[:,55:]=.14
    skin=np.full_like(src,.67)
    active=np.ones_like(src)
    active[:26]=.0
    field=required(src,current,skin,active,1.)
    assert field[72,12]>1.1 and field[72,112]<.91
    assert np.allclose(field[:26],1.)
