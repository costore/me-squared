import numpy as np
import pytest
from scripts import spectacle_shadow as s


def test_ablation_partitions_all_twenty_three_optical_parts():
    roles=s.components()
    assert len(roles)==23 and len(set(roles))==23
    assert roles['Inner bevel.R']=='rim' and roles['Nose rest.L']=='support'
    assert roles['Lens.R']=='optics' and roles['Bridge']=='bridge'
    assert set(s.hidden(roles,'unobstructed'))==set(roles)
    assert set(s.hidden(roles,'support'))=={k for k,v in roles.items() if v=='support'}
    with pytest.raises(ValueError):
        s.hidden(roles,'irrelevant')


def test_signed_residual_separates_dark_lines_from_overexposed_edges():
    p=np.full((77,65),.55)
    test=p.copy()
    test[:,24:33]-=.125
    weights=np.ones_like(p)
    zone=s.line_weights(p,test,weights,1.)
    a=s.measure(p,test,zone)
    b=s.measure(p,p,zone)
    assert a['dark']>13. and a['residual']>b['residual']+13.
    assert b['dark']==pytest.approx(0.)
    zone2=s.line_weights(p,p-(test-p),weights,1.)
    assert zone.sum()>zone2.sum()+5.


def test_lane_coverage_is_stable_and_excludes_frame_pixels():
    from scripts.shadow_profiles import masks
    frame=np.zeros((160,257),bool)
    frame[:,90:98]=True
    path=[{'path':[[103,12],[102,57],[91,88]]},{'path':[[164,8],[165,75],[188,127]]}]
    w=masks(frame,path,1.)
    assert len(w)==2
    for t in w:
        assert t.shape==frame.shape and t.sum()>141
        assert not (t[frame]>0).any()
