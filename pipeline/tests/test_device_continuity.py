import numpy as np
import pytest
from scripts import device_continuity as dc


def test_wrap_and_internal_processing_switches():
    states=['CPU','CPU','GPU','GPU','GPU','GPU','GPU','GPU','GPU','GPU','GPU','GPU']
    assert dc.boundary(states)==[0,2]
    assert dc.around(12,[0],2)==[0,1,10,11]
    assert dc.around(12,[0,2],2)==[0,1,2,3,10,11]
    with pytest.raises(ValueError):
        dc.boundary(states+['unknown'])


def test_colour_guard_is_stationary_for_constant_drift():
    stream=np.array([[2.,3.,4.],[3.,4.,5.],[4.,5.,6.]])
    assert dc.hue(*stream)['ok']
    assert not dc.hue(stream[0],stream[1]*[1.,1.6,1.],stream[2])['ok']
    assert not dc.hue(stream[0],stream[1]+5.,stream[2])['ok']
    with pytest.raises(ValueError):
        dc.hue(stream[0],stream[1],np.array([5.]))


def test_collage_or_palette_not_a_camera_sample(tmp_path):
    from PIL import Image
    p=tmp_path/'plate.png'
    Image.new('P',(44,64)).save(p)
    assert not dc.sensor(p)
    Image.new('RGB',(44,64)).save(p)
    assert dc.sensor(p)
    p.write_bytes(b'wrong type')
    assert not dc.sensor(p)
