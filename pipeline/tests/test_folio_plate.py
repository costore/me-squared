import numpy as np
import pytest
from scripts import folio_plate as f


def test_sensor_plane_and_scene_against_registered_plates():
    known=dict(sensor=['HORIZONTAL',36.],matrix=np.eye(4).tolist(),response=['Standard','None',0.,1.],
               lens=52.3,focus=10.,dof=False,glasses=True,threshold=.018,seed=395,frame=[3071,4096],samples=104)
    found=dict(known,sensor=['HORIZONTAL',36.,24.],lights=dict(key=1))
    assert f.agrees(found,known)
    for k,v in [('lens',52.2),('matrix',np.zeros((4,4))),('dof',True),('focus',8.),
                ('response',['AgX','None',0.,1.]),('seed',0),('glasses',False),('frame',[3072,4096]),
                ('sensor',['VERTICAL',36.,24.]),('threshold',.0187),('samples',7)]:
        assert not f.agrees(dict(found,**{k:v}),known),k
    with pytest.raises(ValueError):
        f.agrees(found,{})


def test_existing_scene_preview_scaled_from_film():
    assert f.frame([3071,4096],1056)==[792,1056]
    assert f.frame([4096,2662],1056)==[1056,686]
    assert f.frame([4096,2662],4096)==[4096,2662]
    with pytest.raises(ValueError):
        f.frame([4096,-1],1024)


def test_render_check_prevents_invalid_scene_promotion():
    source=np.full((110,82,3),512,np.uint16)
    source[40:80,10:52]=42000
    assert f.overview(source,source)['within']
    assert f.overview(source,np.ascontiguousarray(source[:,::-1]))['within'] is False
    assert not f.overview(source,source//2)['within']
    with pytest.raises(ValueError):
        f.overview(source.astype('uint8'),source)
