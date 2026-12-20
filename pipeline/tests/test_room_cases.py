import pytest
import numpy as np
from scripts import room_cases as room


def test_four_choices_are_verified_and_diagnostics_cannot_be_published():
    one=[.0,0.,2.5]
    actual=dict(baseline=dict(rotation=one),retained=[dict(rotation=[0.,0.,float(i)]) for i in range(-2,2)])
    entries=room.proposals(actual)
    assert list(entries)==['base','dark','r1','r2','r3','r4']
    assert not entries['base']['disable'] and entries['base']['angles']==one
    assert entries['dark']['disable']
    assert entries['r1']['angles']==[.0,.0,-2.]
    for bad in [one,[0.,0.,4.],[3.,0.,0.],[.12,.1,.8]]:
        row=dict(actual,retained=[dict(rotation=bad)]*4)
        with pytest.raises(ValueError):
            room.proposals(row)


def test_duplicate_render_metadata_detects_foreground_or_response_change():
    stamp=dict(settings={'samples':60},camera=[[1.,0.,0.,.24]],geometry={'Iris.L':[[47,36]]},
                fixed={'gamma':.64,'exposure':.5},box=[0,2,42,67],engine='CPU')
    assert room.compatible(stamp,stamp)
    for k in stamp:
        assert not room.compatible(stamp,dict(stamp,**{k:None}))
