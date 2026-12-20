"""Use lateral Cycles controls to choose a smooth deficit correction in anatomical coordinates."""
import numpy as np
import pytest
from scripts import skin_gradient as g


def chart(strengths,base):
    return [dict(raw=dict(anchor=[.004]*4,energy=(.004*np.sqrt(
        base[:,None]**2+np.ones((3,4))*u**2*.25)))) for u in strengths]


def test_weaker_local_variation_receives_larger_correction_even_with_global_highlights():
    amplitudes=np.array([0.,.45,.65,.72,1.,1.26])
    base=np.array([1.04,.79,.49])
    trial=chart(amplitudes,base)
    response=g.estimate(trial,amplitudes)
    assert np.all(np.diff(response['gain'])>.06)
    assert response['gain'][0]<.26 and response['gain'][-1]>.84
    assert np.all(np.abs(response['power']-.25)<1.e-5)
    trial[3]['raw']['energy']*=5.
    assert np.allclose(response['gain'],g.estimate(trial,amplitudes)['gain'])
    with pytest.raises(ValueError):
        g.estimate(trial,amplitudes[1:])


def test_each_side_has_its_own_ramp_no_pigment_can_spill_onto_observed_uvs():
    z=np.linspace(25.,80.,201)
    point=np.repeat(z[:,None],3,1)
    other=point.copy()
    other[:,0]*=-1.
    response=[dict(sign=1,gain=np.array([.2,.54,.9])),dict(sign=-1,gain=np.array([.3,.6,.95]))]
    initial=np.ones(len(z));initial[z>75]=0.
    right=g.envelope(point,initial,response)
    left=g.envelope(other,initial,response)
    assert np.all(left[z<75]>right[z<75])
    assert not np.any(left[z>75]) and not np.any(right[z>75])
    assert np.max(abs(np.diff(left[z<75])))<.033
    with pytest.raises(ValueError):
        g.envelope(point,initial,response[:1])
