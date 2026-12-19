import numpy as np
from scripts.camera import Camera


def panel():
    x,y=np.meshgrid(np.linspace(-30,30,46),np.linspace(-22,22,38))
    idx=np.arange(x.size).reshape(x.shape)
    faces=np.stack([idx[:-1,:-1],idx[:-1,1:],idx[1:,1:],idx[1:,:-1]],2).reshape(-1,4)
    p=np.stack([x,y,x*0.0],2).reshape(-1,3)
    cam=Camera(760,610,[0.,0.,0.,4.,3.1,250.,990])
    return p,faces,cam


def test_reconstruct_relief_from_normals_with_unchanged_camera_coordinates():
    from scripts.normal_prior import integrate
    from scripts.bake import recompute
    p,q,cam=panel()
    u=cam.project(p)
    x,y=p[:,:2].T
    height=.79*np.exp(-((x-4.)/10.)**2-(y/8.)**2)
    fitted=cam.unproject(u,cam.depth(p)-height)
    normal=recompute(fitted,q)
    good=(abs(x)<27)&(abs(y)<20)
    corrected=integrate(p,q,cam,normal,good,2.3)
    h=cam.depth(p)-cam.depth(corrected)
    np.testing.assert_allclose(cam.project(corrected),u,atol=1.e-4)
    assert np.corrcoef(h[good],height[good])[0,1]>.96 and h.max()>.50
    assert np.max(abs(h[~good]))<1.e-4
    assert np.isfinite(corrected).all()


def test_invalid_slope_is_ignored_for_locked_vertices():
    from scripts.normal_prior import integrate
    p,q,cam=panel()
    normals=np.full_like(p,np.nan)
    np.testing.assert_allclose(integrate(p,q,cam,normals,np.zeros(len(p)),.9),p)


def test_camera_axes_recover_normal_signs_without_flipping_either_side_of_face():
    from scripts.normal_prior import calibrate_axes
    from scripts.groom import unit
    p,_,_=panel()
    a=unit(p+[1.,-2.,47.])
    b=a*np.array([1.,-1.,1.])
    n,report=calibrate_axes(a,b,np.ones(len(p)))
    np.testing.assert_allclose(n,a,atol=1.e-6)
    assert min(report['correlations'])>.999 and report['signs'].tolist()==[1,-1,1]


def test_directional_bake_is_specific_to_verified_vertex_registration(tmp_path):
    import pytest
    from scripts.advanced import check_basis
    parent=tmp_path/'portrait'
    reference=tmp_path/'neural_base'
    for folder in (parent,reference):
        folder.mkdir()
        np.save(folder/'delta.npy',np.ones((4,3),np.float32))
    delta=np.ones((4,3))*.05
    assert check_basis(reference,parent,delta)
    np.save(parent/'delta.npy',np.zeros((4,3)))
    with pytest.raises(ValueError,match='registration'):
        check_basis(reference,parent,delta)
    with pytest.raises(ValueError):
        check_basis(parent,parent,np.full((4,3),np.nan))
