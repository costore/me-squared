import numpy as np
import pytest
from scripts import profile_layers as layer


def test_discriminate_horizontal_shading_from_smooth_falloff():
    y,x=np.mgrid[:440,:510]
    base=(.47+.00052*x-.00032*y)[:,:,None]*np.ones((1,1,3))
    rows=[206,217]
    support=[104,319]
    baseline=layer.band(base,rows,support,22)
    assert abs(baseline['trough'])<1.e-5
    tinted=base.copy()
    tinted[206:217,104:319]-=.064
    evidence=layer.band(tinted,rows,support,22)
    assert .063<evidence['trough']<.065
    assert evidence['below']>.36
    with pytest.raises(ValueError):
        layer.band(base,[1,4],support,10)


def test_surface_layer_recipe_outputs_matching_camera_coordinates():
    for x,side in [(0,'left90'),(1,'right90')]:
        rect=layer.bounds(side,1024,1280)
        other=layer.bounds(('right90','left90')[x],1024,1280)
        assert rect[0]+other[2]==1024 and rect[1]==other[1]
        assert rect[3]>700 and rect[1]<630
    with pytest.raises(ValueError):
        layer.bounds('front',1024,1280)
