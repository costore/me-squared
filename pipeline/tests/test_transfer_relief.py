import numpy as np
import pytest
from scripts import transfer_relief as t


def test_inference_moves_underlying_sculpt_without_losing_observation_and_secondary_height(tmp_path):
    q=np.array([[0,1,2,3]],dtype='i')
    uv=np.array([[[0.,0.],[1.,0.],[1.,1.],[0.,1.]]],dtype='f')
    photo=np.array([-.03,.011,.0,.06])
    procedural=np.array([.01,-.02,.005,-.008])
    np.savez(tmp_path/'registered.npz',q=q,uv=uv)
    np.savez(tmp_path/'height_sources.npz',photo=photo,procedural=procedural)
    output=t.transfer(tmp_path,4,q,uv)
    assert all(np.array_equal(a,b) for a,b in zip(output,[photo,procedural]))
    with pytest.raises(ValueError,match='changed'):
        t.transfer(tmp_path,4,np.roll(q,1,axis=1),uv)
    with pytest.raises(ValueError,match='changed'):
        t.transfer(tmp_path,4,q,uv+.01)
    with pytest.raises(ValueError):
        t.transfer(tmp_path,5,q,uv)
    np.savez(tmp_path/'height_sources.npz',photo=photo*np.nan,procedural=procedural)
    with pytest.raises(ValueError,match='height'):
        t.transfer(tmp_path,4,q,uv)


def test_registration_audits_delta_correspondence_contacts_and_bake():
    info=dict(non_neighbor_intersections=0,backfacing_normals=0,triangle_reversals=0,flipped_neighbors=0,
         zero_area_faces=0,nonmanifold_edges=0,loose_vertices=0,bake_coverage=.9995,
         delta_sha='key',contact=dict(minimum_over_42mm=.025,crossed_fraction=0.))
    assert t.safe(info,'key')
    for k,v in [('non_neighbor_intersections',3),('bake_coverage',.953),('delta_sha','other'),
              ('contact',dict(crossed_fraction=.2,minimum_over_42mm=.0))]:
        assert not t.safe(dict(info,**{k:v}),'key')
