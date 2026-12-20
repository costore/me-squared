from scripts import ostia as model
import numpy as np


def site(v):
    n=len(v)
    return dict(xyz=np.array(v,float),tangent=np.tile([1.,0.,0.],(n,1)),
                normal=np.tile([0.,0.,1.],(n,1)),strength=np.ones(n),radius=np.full(n,.054),
                reflectance=np.zeros(n),warmth=np.ones(n))


def test_opening_in_millimetres_flows_in_direction_of_fibre():
    a=site([[1.,2.,5.]])
    p=a['xyz']+[[0.,0.,0.],[.085,0.,0.],[0.,.085,0.],[0.,.15,0.],[0.,0.,.38],[2.,0.,0.]]
    h,core,_,_=model.relief(p,a)
    assert -.031<h[0]<-.009
    assert .0<h[3]<.009
    assert h[4]==h[5]==0
    assert core[0]>core[1]>core[2] and core[4]==0.


def test_collars_do_not_stack_and_retain_metric_scale():
    a=site([[0.,0.,0.]])
    b=site([[0.,0.,0.]]*5)
    p=np.array([[0.,0.,0.],[.052,.063,0.]])
    assert np.allclose(model.relief(p,a)[0],model.relief(p,b)[0],atol=1.e-7)
    from scipy.spatial.transform import Rotation
    r=Rotation.from_rotvec([.43,.78,-.29]).as_matrix()
    c={k:v@r if v.ndim==2 else v for k,v in a.items()}
    assert np.allclose(model.relief(p@r,c)[0],model.relief(p,a)[0],atol=1.e-7)


def test_ghost_pits_and_pigment_are_confined_to_measured_roots():
    p=np.array([[0.,0.,0.],[.139,0.,0.],[.019,.075,0.],[0.,0.,5.]])
    mat=dict(albedo=np.full((4,3),.66),specular=np.full(4,.25),roughness=np.full(4,.55))
    a=site([[0.,0.,0.]])
    maps=model.retouch(p,mat,a)
    assert (maps['albedo'][0]<mat['albedo'][0]).all()
    assert maps['roughness'][0]>mat['roughness'][0]
    for key,values in mat.items():
        assert np.allclose(values[-1],maps[key][-1],atol=2.e-6)
