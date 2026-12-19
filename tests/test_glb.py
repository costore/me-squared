import numpy as np
from pathlib import Path


def test_tube_winding_taper_and_parallel_transport():
    from scripts.fibres import tubes
    t=np.linspace(0,1,6)
    p=np.stack([np.sin(t*2)*.25,t*.3,t],1)
    origins=np.eye(3)*2.
    pos=p[None]+origins[:,None]
    rad=np.tile(np.linspace(.08,.014,6),(3,1))
    points,faces=tubes(pos,rad,4)
    assert points.shape==(3*6*4,3)
    assert faces.shape==(3*5*4,4)
    assert np.isfinite(points).all() and 0<=faces.min() and faces.max()<len(points)
    np.testing.assert_allclose(np.linalg.norm(points.reshape(3,6,4,3)-pos[:,:,None],axis=-1),
                               np.repeat(rad[:,:,None],4,axis=2),atol=1.e-6)
    a,b,c,d=points[faces[:4]].transpose(1,0,2)
    assert np.all(np.sum((a-pos[0,0])*np.cross(b-a,d-a),axis=1)>0)
    assert np.all(np.ptp(faces,axis=1)<8)


def test_glb_refuses_incomplete_payload(tmp_path):
    from scripts.glb_audit import parse
    from pytest import raises
    path=tmp_path/'bad.glb'
    path.write_bytes(b'glTF\x02\x00\x00\x00\x20\x00\x00\x00truncated')
    with raises(ValueError,match='length'):
        parse(path)


def test_reinspection_does_not_erase_the_export_and_blender_reopen_evidence(tmp_path,monkeypatch):
    from scripts import glb_audit
    model=tmp_path/'portrait.glb'
    model.write_bytes(b'structural-inspection-unit-test')
    path=model.with_suffix('.json')
    metadata=b'{"reimport":"unit test","khronos":null,"source":"original"}'
    path.write_bytes(metadata)
    primitive=dict(material=0,indices=0,attributes=dict(TANGENT=1,TEXCOORD_0=2))
    skin=dict(pbrMetallicRoughness={'baseColorTexture':{},'metallicRoughnessTexture':{}},normalTexture={})
    nodes=[dict(name='Head • portrait',mesh=0)]
    nodes.extend(dict(name='Gaze.'+side,children=[0,1,2,3]) for side in 'RL')
    nodes.extend(dict(name='Fibres • '+str(i)) for i in range(5))
    parsed=dict(nodes=nodes,meshes=[dict(primitives=[primitive])],materials=[skin],scenes=[{}],
             accessors=[dict(count=6)],images=[dict(bufferView=1)])
    monkeypatch.setattr(glb_audit,'parse',lambda _:parsed)
    assert glb_audit.verify(model)['triangles']==2
    assert path.read_bytes()==metadata
