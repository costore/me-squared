import pytest
import numpy as np

def test_edge_counts_distinguish_boundary_and_inconsistent_orientation():
    from scripts.mesh_audit import topology
    v=np.array([[0,0,0],[1,0,0],[2,0,0],[0,1,0],[1,1,0],[2,1,0]],float)
    q=np.array([[0,1,4,3],[1,2,5,4]])
    good=topology(v,q)
    assert good['boundary_edges']==6
    assert good['flipped_neighbors']==0 and good['nonmanifold_edges']==0
    assert good['zero_area_faces']==0 and good['vertices']==6
    q[-1]=q[-1][::-1]
    assert topology(v,q)['flipped_neighbors']==1
    assert topology(v,np.vstack([q,q[:1]]))['nonmanifold_edges']==1


def test_uv_seam_report_samples_the_two_sides_of_shared_vertices():
    from scripts.mesh_audit import seam_statistics
    q=np.array([[0,1,4,3],[1,2,5,4]])
    uv=np.array([[[.1,.1],[.39,.1],[.39,.7],[.1,.7]],
                 [[.6,.1],[.9,.1],[.9,.7],[.6,.7]]])
    field=np.full((40,82,3),.6,'f')
    ok=seam_statistics(q,uv,field)
    assert ok['seam_vertex_pairs']==2 and ok['mean_abs_rgb_255']<.01
    field[:,45:]=.45
    assert 36.<seam_statistics(q,uv,field)['mean_abs_rgb_255']<40.


def test_lip_relief_should_be_limited_between_close_surfaces():
    from scripts.final_bake import contact_limit
    points=np.array([[0.,-27.,110.],[4.,-37.,114.],[-4.,46.,90.],[0.,8.,122.]])
    weights=contact_limit(points)
    assert weights[0]<.2
    assert (weights[1:]>.70).all()


@pytest.mark.portrait_data
def test_corrected_external_commissure_preserves_head_and_fills_lateral_gap():
    from scripts.correct_surface import commissures,lip_section
    from scripts.generate_textures import load_level
    from scripts.common import CP
    from scripts.bake import check_normals
    v,n,q,_=load_level(0,1)
    v+=np.load(CP/'feedback/p06_strands/delta.npy')
    candidate=commissures(v,n)
    section=lip_section(candidate,n,q,res=65)
    side=(abs(section['x'])<21.3)&(abs(section['x'])>20.1)
    assert min(section['gap'][side])>.009
    assert not check_normals(v,candidate,q)
    assert abs(candidate-v).max()<.071


def test_micro_pores_are_deterministic_have_shoulders_and_are_signed():
    from scripts.final_bake import cellular_pores
    y,x=np.mgrid[-5:5:.025,-6:6:.025]
    points=np.stack([x,y,np.zeros_like(x)],2).reshape(-1,3).astype('f')
    heights=cellular_pores(points,.396,97).reshape(y.shape)
    assert heights.min()<-.014 and .001<heights.max()<.015
    assert np.std(heights)<.01
    np.testing.assert_allclose(heights.ravel()[:17],cellular_pores(points[:17],.396,97))


def test_seam_equalisation_is_local_and_continuous_across_entire_edge():
    from scripts.mesh_audit import match_seams,seam_statistics
    q=np.array([[0,1,4,3],[1,2,5,4]])
    uv=np.array([[[.1,.1],[.35,.1],[.35,.8],[.1,.8]],
                 [[.6,.1],[.9,.1],[.9,.8],[.6,.8]]])
    img=np.full((120,220,3),.6,'f')
    img[:,110:]=.3
    out=match_seams(q,uv,img,9.)
    assert seam_statistics(q,uv,out)['p95_abs_rgb_255']<1.
    assert abs(out[54,76,1]-out[54,132,1])<.01
    np.testing.assert_array_equal(out[:,:40],img[:,:40])
    np.testing.assert_array_equal(out[:,160:],img[:,160:])
