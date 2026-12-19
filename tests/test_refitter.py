import numpy as np


def test_layout_uses_observed_parallax_and_scalable_footprint():
    from scripts.refitter import directions
    sources=[dict(azimuth=-27.,elevation=57.,rmse_mm=.46),dict(azimuth=-14.,elevation=36.,rmse_mm=2.)]
    opt=dict(angles=[[0,76,.6]],offsets=[[0.,0.,.102],[4.,2.,.49]],n_sources=1)
    rows=directions(sources,opt)
    assert len(rows)==3
    assert [-27.,57.,.102] in rows and [-23.,59.,.49] in rows
    assert len(opt['angles'])==1


def test_keep_diffuse_sources_and_avoid_narrow_occluder_caustic():
    from scripts.refitter import selected
    rows=[dict(diameter=d,position=pt) for d,pt in [(.09,[.38,-.26,.7]),(.07,[.15,-.72,.14]),(.6,[.38,-.26,.7])]]
    rows.append(dict(position=None))
    assert selected(rows,.27,.32).tolist()==[False,True,True,True]
