import numpy as np
import pytest
from scripts import iris_clarity as ic


def test_clearance_requires_real_pupil_and_annular_detail():
    pupil=dict(contrast=.023,pupil=.016,mist=.15,dark=.095,glint=.046,bright=.031)
    result=dict(score=.65,aperture=dict(median=.051,near_black=.11,peak=.542,active=.067,
                       cluster=.018),iris_shape=.80,clip=.0,sclera=.174,tint=.012,skin=5.,detail=1.02)
    base=dict(score=.9,pupil=pupil)
    choice=dict(**result,pupil=pupil,ring=1.)
    assert ic.admit(base,choice)
    assert not ic.admit(base,dict(choice,pupil=dict(pupil,glint=.09)))
    assert not ic.admit(base,dict(choice,ring=.967))
    assert not ic.admit(base,dict(choice,detail=.85))
    assert not ic.admit(base,dict(choice,score=.745))


def test_per_lamp_combination_is_bounded_and_deterministic():
    a,b=ic.samples(6),ic.samples(6)
    assert a==b and len(a)==64
    assert all(1==sum(k in v for k in ic.m.OPT['anchors']) for v in a)
    assert {k for q in a for k in q if k in ic.m.OPT['anchors']}==set(ic.m.OPT['anchors'])
    assert all(0<=x<=2 for v in a for x in v.values())
    assert len({tuple(sorted(v.items())) for v in a})==len(a)
    assert all(x['Dome']<.12 for x in a)


def test_spectra_require_compatible_sensors():
    a=np.zeros((40,50,3),'f')
    with pytest.raises(ValueError):
        ic.band(a,a[:30],np.ones((40,50),'u1'),1024)
    with pytest.raises(ValueError):
        ic.band(a,a,np.ones((53,50),'u1'),1024)
    with pytest.raises(ValueError):
        ic.band(a,a,np.zeros((40,50),'u1'),1024)
