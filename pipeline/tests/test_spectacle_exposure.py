import numpy as np
import pytest
from scripts import spectacle_exposure as q


def test_linear_meter_measures_luminance_not_gamma_corrected_values():
    meta=dict(gamma=.65,exposure=1.)
    rgb=np.full((57,47,3),.13)
    from scripts.regions import srgb
    encoded=np.rint(srgb(rgb*2.)**(1/.65)*65535).astype('uint16')
    actual=q.decode(encoded,meta)
    assert np.allclose(actual,rgb,atol=1.e-5)
    with pytest.raises(ValueError):
        q.decode(encoded.astype('u1'),meta)


def test_complete_factor_design_and_interactions_reconstruct_all_lighting_changes():
    measurements={k:float(2.**(a*.8+b*.2+c*.35+a*b*1.24+a*b*c*.09))
                  for k,(a,b,c) in q.conditions().items()}
    terms=q.effects(measurements)
    assert terms['room']==pytest.approx(.8)
    assert terms['spectacles']==pytest.approx(.2)
    assert terms['pigment']==pytest.approx(.35)
    assert terms['room_spectacles']==pytest.approx(1.24)
    assert terms['room_spectacles_pigment']==pytest.approx(.09)
    measurements.pop(next(iter(measurements)))
    with pytest.raises(ValueError):
        q.effects(measurements)
