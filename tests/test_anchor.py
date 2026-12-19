import numpy as np


def flat():
    from scripts.anchor import Contact
    pts=np.array([[-3.,-3.,0.],[3.,-3.,0.],[3.,3.,0.],[-3.,3.,0.]],'f')
    data=np.array([[0,1,2,3]],'i')
    normals=np.tile([0.,0.,1.],(4,1)).astype('f')
    return Contact(pts,data,normals)


def test_contact_projects_inside_large_faces_without_vertex_quantisation():
    test=np.array([[[.5,1.2,.045],[-1.,-.5,-.074],[.4,-.1,.007]]],'f')
    d,n=flat().distance(test)
    np.testing.assert_allclose(d,test[:,:,2],atol=1.e-6)
    np.testing.assert_allclose(n[:,:,2],1.,atol=1.e-6)


def test_root_inside_tip_clear_preserve_other_points():
    from scripts.anchor import seat
    p=np.zeros((3,11,3),'f')
    p[:,:,0]=np.linspace(-1.,1.,11)
    p[0,:,2]=np.linspace(-.073,1.1,11)
    p[1,:,2]=np.linspace(.3,1.7,11)
    p[2,:,2]=np.linspace(-.09,-.2,11)
    out,result=seat(p,flat(),.021,.067,.155,2)
    np.testing.assert_allclose(out[0],p[0],atol=1.e-6)
    assert (out[:,0,2]<-.012).all() and (out[:,-1,2]>.06).all()
    assert result['before']['unattached']==1 and result['after']['submerged_tips']==0
