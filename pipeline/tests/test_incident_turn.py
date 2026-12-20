from scripts import incident_turn as t
from scripts import incident_aim as a
import numpy as np
import pytest


def test_world_positions_come_from_actual_measured_kernel():
    d=a.rotations()[4321]
    q=dict(id=4321,gain=1.13,angles=t.a.Rotation.from_matrix(d).as_euler('xyz').tolist(),tint=[.94,1.,1.004])
    proposal=t.light('loft',q)
    assert np.allclose(proposal['rotation'],d)
    assert 'file' in proposal
    with pytest.raises(ValueError):
        t.light('loft',dict(q,id=4312))
    with pytest.raises(ValueError):
        t.light('loft',dict(q,tint=[1.,1.,0.]))


def test_initial_selection_does_not_inspect_validation_error():
    rows={'control':dict(observed=dict(fit=.05,held=.07)),
          'loft_01':dict(observed=dict(fit=.136,held=.17)),
          'loft_02':dict(observed=dict(fit=.077,held=.22))}
    assert t.select(rows,['loft_01','loft_02'])=='loft_02'
    rows['loft_02']['observed']['held']=1.
    assert t.select(rows,['loft_01','loft_02'])=='loft_02'
    with pytest.raises(ValueError):
        t.select(rows,['loft_01','loft_04'])
