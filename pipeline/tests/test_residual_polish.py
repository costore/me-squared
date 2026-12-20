"""The second update is restricted to locations where the first transfer was predictive."""
import numpy as np
import pytest
from scripts import residual_polish as m


def test_confidence_rejects_worsening_and_constant_offsets():
    y,x=np.indices((191,402))
    support=np.ones_like(y,dtype='f')
    a=(np.sin(x*.89)+np.cos(y*1.4)).astype('f')*.029
    b=a*np.where(x<200,.56,1.15).astype('f')
    gain=m.reliability(a,b,support,1.)
    assert np.median(gain[48:-48,48:158])>.89
    assert np.max(gain[48:-48,248:356])<.005
    assert np.max(m.reliability(.11*support,.006*support,support,1.))<.02
    with pytest.raises(ValueError):
        m.reliability(a,b[:-1],support,1.)


def test_bounds_are_stricter_than_first_pass_and_independent_seeds():
    assert m.OPT['limit']<=.6*m.rf.OPT['limit']
    assert m.OPT['trial_seed']!=m.rf.OPT['trial_seed']
    assert m.OPT['proof']['seed']!=m.rf.OPT['proof']['seed']
    assert m.OPT['minimum_gain']>=m.rf.OPT['minimum_gain']
